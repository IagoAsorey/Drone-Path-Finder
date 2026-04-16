import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path

try:
    import rasterio
    from rasterio.warp import reproject, Resampling, transform as rio_transform
    from rasterio.transform import from_bounds
except ImportError:
    rasterio = None

try:
    from scipy.interpolate import splprep, splev
except ImportError:
    splprep = None

# --- FUNCIONES DE RASTER Y COORDENADAS ---
def load_raster_as_grid(path, width, height, fallback_crs=None):
    with rasterio.open(path) as ds:
        arr, transform, crs = ds.read(1), ds.transform, ds.crs
        if crs is None and fallback_crs is not None: crs = fallback_crs
        dst_crs = 'EPSG:4326'
        crs_str = crs if isinstance(crs, str) else (crs.to_string() if crs is not None else None)
        
        needs_resize = arr.shape != (height, width)
        needs_reproject = crs_str is not None and crs_str != dst_crs
        
        if needs_reproject:
            b = rio_transform(crs, dst_crs, [ds.bounds.left, ds.bounds.right], [ds.bounds.bottom, ds.bounds.top])
            dst = np.zeros((height, width), dtype=arr.dtype)
            dst_transform = from_bounds(b[0][0], b[1][0], b[0][1], b[1][1], width, height)
            reproject(arr, dst, src_transform=transform, src_crs=crs,
                      dst_transform=dst_transform, dst_crs=dst_crs, resampling=Resampling.nearest)
            arr, transform, crs = dst, dst_transform, dst_crs
        elif needs_resize:
            arr = ds.read(1, out_shape=(height, width), resampling=Resampling.nearest)
            transform = ds.transform * ds.transform.scale(ds.width / width, ds.height / height)
            
        if crs is None: crs = dst_crs
        return arr, transform, crs

def raster_latlon_to_grid(lat, lon, transform, crs, ny_cells):
    crs_str = crs if isinstance(crs, str) else (crs.to_string() if crs is not None else "EPSG:4326")
    if crs_str != "EPSG:4326":
        r = rio_transform("EPSG:4326", crs, [lon], [lat])
        lon, lat = r[0][0], r[1][0]
    col, row = (~transform) * (lon, lat)
    return int(round(col)), int(round(ny_cells - 1 - row))

def build_raster_graph(obstacles_grid, elevation_grid, connectivity, climb_penalty, elev_penalty):
    h, w = obstacles_grid.shape
    dirs = [(1,0,1.),(-1,0,1.),(0,1,1.),(0,-1,1.)]
    if connectivity == 8:
        dirs += [(1,1,np.sqrt(2)),(1,-1,np.sqrt(2)),(-1,1,np.sqrt(2)),(-1,-1,np.sqrt(2))]
        
    elev_mean = np.mean(elevation_grid)
    G = nx.DiGraph()
    G.add_nodes_from((x,y) for y in range(h) for x in range(w) if not obstacles_grid[y,x])
    
    for x,y in G.nodes:
        eu = float(elevation_grid[y,x])
        for dx, dy, base in dirs:
            nx_, ny_ = x+dx, y+dy
            if 0 <= nx_ < w and 0 <= ny_ < h and not obstacles_grid[ny_,nx_]:
                ev = float(elevation_grid[ny_,nx_])
                # Penalización por elevación y pendiente (de tu lógica original)
                coste = base + max(0., ev-eu) * climb_penalty + max(0., (eu+ev)/2 - elev_mean) * elev_penalty
                G.add_edge((x,y), (nx_,ny_), weight=coste)
    return G

# --- HERRAMIENTAS DE GRAFO Y RUTAS ---
def reconcile_start_end_to_connected_component(graph, start, end):
    def _sqdist(a, b): return (a[0]-b[0])**2 + (a[1]-b[1])**2
    if graph.number_of_nodes() == 0: raise ValueError("Sin celdas transitables")
    if start in graph and end in graph and nx.has_path(graph, start, end): 
        return start, end, False
    
    comps = list(nx.connected_components(graph.to_undirected()))
    nearest = lambda nodes, ref: min(nodes, key=lambda n: _sqdist(n, ref))
    pairs = [(nearest(c, start), nearest(c, end)) for c in comps]
    new_start, new_end = min(pairs, key=lambda p: _sqdist(p[0], start) + _sqdist(p[1], end))
    return new_start, new_end, True

def select_waypoints_along_path(path, count):
    n = len(path) - 1
    if n <= count: return path[1:-1]
    idx = {min(max(1, int(round(i * n / (count + 1)))), n - 1) for i in range(1, count + 1)}
    return [path[i] for i in sorted(idx)]

def build_route_with_tsp(graph, pts):
    full_route = []
    for u, v in zip(pts[:-1], pts[1:]):
        try:
            seg = nx.shortest_path(graph, u, v, weight='weight')
            full_route.extend(seg[1:] if full_route else seg)
        except nx.NetworkXNoPath:
            print(f"Sin ruta entre {u} y {v}")
    return full_route

def smooth_route(route, num_points=500, smoothing=2.0):
    if splprep is None or len(route) < 4: return route
    pts = [route[0]]
    for p in route[1:]:
        if p != pts[-1]: pts.append(p)
    if len(pts) < 4: return route
    
    try:
        xs, ys = zip(*pts)
        tck, _ = splprep([xs, ys], s=smoothing, k=3)
        xs_s, ys_s = splev(np.linspace(0, 1, num_points), tck)
        xs_s[0], ys_s[0] = route[0]
        xs_s[-1], ys_s[-1] = route[-1]
        return list(zip(xs_s, ys_s))
    except Exception:
        return route

# --- FUNCIÓN PRINCIPAL DE EJECUCIÓN POR CIUDAD ---
def ejecutar_simulacion_ciudad(nombre_ciudad, config):
    print(f"\n[{nombre_ciudad}] Iniciando simulación con mapas reales...")
    if rasterio is None:
        print("Rasterio no está disponible.")
        return
        
    nx_cells, ny_cells = config['grid_size']
    obs_file, elev_file = config['pop_raster'], config['elev_raster']
    
    # 1. Cargar Rasters
    with rasterio.open(elev_file) as ds_elev: 
        elev_fallback_crs = ds_elev.crs
    
    elev_arr, elev_transform, elev_crs = load_raster_as_grid(elev_file, nx_cells, ny_cells)
    elev_arr = np.flipud(elev_arr)
    
    obs_arr, _, _ = load_raster_as_grid(obs_file, nx_cells, ny_cells, fallback_crs=elev_fallback_crs)
    obs_arr = np.flipud(obs_arr)
    
    # 2. Rejilla de Obstáculos (Población)
    obstacles_grid = (obs_arr > config.get('pop_threshold', 20)).astype(np.uint8)
    
    # 3. Mapear Coordenadas Reales -> Coordenadas de Grid
    start = raster_latlon_to_grid(*config['start'], elev_transform, elev_crs, ny_cells)
    end = raster_latlon_to_grid(*config['end'], elev_transform, elev_crs, ny_cells)
    
    # Asegurar que inicio/fin son transitables
    for x, y in (start, end): 
        if 0 <= x < nx_cells and 0 <= y < ny_cells:
            obstacles_grid[y, x] = 0
            
    # 4. Construir Grafo Físico Real y Ruta
    G = build_raster_graph(obstacles_grid, elev_arr, config.get('connectivity', 4), config.get('climb_penalty', 0.5), config.get('elev_penalty', 0.005))
    
    start_u, end_u, _ = reconcile_start_end_to_connected_component(G, start, end)
    
    try: 
        path = nx.shortest_path(G, start_u, end_u, weight='weight')
    except Exception as e: 
        print(f"Error trazando ruta básica: {e}"); return
        
    # Añadir waypoints y hacer TSP
    inter = select_waypoints_along_path(path, config['waypoints'])
    full_route = build_route_with_tsp(G, [start_u] + inter + [end_u])
    smooth = smooth_route(full_route)
    
    # 5. Generar y Guardar Animación GIF
    Path(config['out_gif']).parent.mkdir(parents=True, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10,6))
    ax.imshow(elev_arr, origin='lower', cmap='terrain', alpha=0.7, extent=(-0.5, nx_cells-0.5, -0.5, ny_cells-0.5))
    
    obs_y, obs_x = np.where(obstacles_grid)
    ax.scatter(obs_x, obs_y, c='black', s=25, marker='s', label="Población (Obstáculo)")
    
    if inter:
        wx, wy = zip(*inter)
        ax.scatter(wx, wy, c='blue', s=50, marker='o', label="Waypoints")
        
    ax.scatter([start_u[0]], [start_u[1]], c='green', s=120, marker='*', label='Inicio')
    ax.scatter([end_u[0]], [end_u[1]], c='red', s=120, marker='*', label='Fin')
    
    line, = ax.plot([], [], c='red', lw=2.5, label='Ruta Drone')
    dot, = ax.plot([], [], 'ro', markersize=8, zorder=7)
    
    ax.legend()
    ax.set_title(f'Ruta Óptima (Elevación y Población) - {nombre_ciudad}')
    
    anim_path = smooth or full_route
    sx, sy = zip(*anim_path)
    
    def init():
        line.set_data([], [])
        dot.set_data([], [])
        return line, dot
        
    def update(f):
        p = anim_path[min(f, len(anim_path)-1)]
        line.set_data(sx, sy)
        dot.set_data([p[0]], [p[1]])
        return line, dot

    print(f"Guardando animación en {config['out_gif']}...")
    ani = FuncAnimation(fig, update, frames=len(anim_path), init_func=init, blit=True, interval=20)
    ani.save(config['out_gif'], writer=PillowWriter(fps=20))
    plt.close()
    print(f"[{nombre_ciudad}] Finalizado OK.\n")
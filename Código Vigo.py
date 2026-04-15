import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import random
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
resource_path = lambda filename: SCRIPT_DIR / filename
def require_file(path, description):
    p = Path(path)
    if not p.is_file(): raise FileNotFoundError(f"No se encontro {description}: {p}")
    return p
_sqdist = lambda a, b: (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
def _save_animation(ani, output_path, ok_prefix, err_prefix):
    try:
        ani.save(output_path, writer=PillowWriter(fps=20)); print(f"{ok_prefix} {output_path}")
    except Exception as e:
        print(f"{err_prefix}: {e}")
nx_cells, ny_cells, connectivity = 45, 30, 4
OBSTACLE_RASTER, ELEVATION_RASTER = resource_path("poblacion vigo.tif"), resource_path("elevacion vigo.tif")
START_LATLON, END_LATLON = (42.22216, -8.63212), (42.1879648, -8.7139768)
WAYPOINT_COUNT, POP_THRESHOLD = 9, 20
ELEV_PENALTY, CLIMB_PENALTY, SAVE_ANIMATIONS = 0.005, 0.5, True
OUTPUT_RASTER_ROUTE = resource_path("ruta_vigo.png")
OBSTACLE_PREVIEW, ELEVATION_PREVIEW = resource_path("obstaculos_vigo_raster.png"), resource_path("elevacion_vigo_raster.png")
TSP_ANIMATION, RASTER_ANIMATION = resource_path("tsp_original_vigo_animation.gif"), resource_path("tsp_path_vigo_animation.gif")
A = 3.0
def wind_field(i, j):
    cx, cy = nx_cells / 2.0, ny_cells / 2.0
    dx, dy = i - cx, j - cy
    wx = 0.8 * (-dy) + 0.2 * (-dx)
    wy = 0.8 * dx    + 0.2 * (-dy)
    norm = np.hypot(wx, wy)
    return np.array([wx, wy]) * (A / norm) if norm > 1e-5 else np.zeros(2)
def weight_func(u, v, data=None):
    u, v = np.array(u), np.array(v)
    d = (v - u) / np.linalg.norm(v - u)
    return np.linalg.norm(v - u) * np.exp(-0.5 * np.dot(wind_field(u[0], u[1]), d))
# --- OBSTÃCULOS Y PUNTOS ---
obstacles = ([(10, j) for j in range(ny_cells) if not (8  <= j <= 12)] +
             [(20, j) for j in range(ny_cells) if not (3  <= j <= 7 )] +
             [(i,  j) for i  in range(14, 17)  for j  in range(8, 13)])
obstacle_set = set(obstacles)
points = []
while len(points) < 10:
    p = (random.randint(0, nx_cells-1), random.randint(0, ny_cells-1))
    if p not in obstacle_set and p not in points:
        points.append(p)
# --- GRAFO CON VIENTO ---
neighbours = [(1,0),(-1,0),(0,1),(0,-1)] + ([(1,1),(1,-1),(-1,1),(-1,-1)] if connectivity == 8 else [])
G = nx.Graph()
for i in range(nx_cells):
    for j in range(ny_cells):
        if (i,j) not in obstacles:
            G.add_node((i,j))
for (i,j) in G.nodes:
    for di,dj in neighbours:
        if (i+di,j+dj) in G.nodes:
            G.add_edge((i,j),(i+di,j+dj), weight=np.hypot(di,dj))
for u, v, d in G.edges(data=True):
    d['weight'] = weight_func(u, v, d)
# --- TSP (CHRISTOFIDES) ---
tsp_G, pair_paths = nx.Graph(), {}
print("Computing all-pairs shortest paths...")
for i in range(len(points)):
    for j in range(i+1, len(points)):
        u, v = points[i], points[j]
        try:
            dist, seg = nx.single_source_dijkstra(G, u, v, weight='weight')
            tsp_G.add_edge(u, v, weight=dist)
            pair_paths[(u,v)], pair_paths[(v,u)] = seg, seg[::-1]
        except nx.NetworkXNoPath:
            print(f"No path between {u} and {v}")
print("Solving TSP using Christofides algorithm...")
tsp_cycle = nx.approximation.traveling_salesman_problem(tsp_G, weight='weight', cycle=True, method=nx.approximation.christofides)
full_path = []
for k in range(len(tsp_cycle)-1):
    seg = pair_paths[(tsp_cycle[k], tsp_cycle[k+1])]
    full_path.extend(seg[1:] if k > 0 else seg)
print("TSP Tour computed.")
# --- VISUALIZACIÃ“N TSP ---
x_nodes, y_nodes = zip(*G.nodes)
fig, ax = plt.subplots(figsize=(10, 6))
X, Y = np.meshgrid(np.arange(nx_cells), np.arange(ny_cells))
U = np.array([[wind_field(i,j)[0] for i in range(nx_cells)] for j in range(ny_cells)])
V = np.array([[wind_field(i,j)[1] for i in range(nx_cells)] for j in range(ny_cells)])
ax.quiver(X, Y, U, V, color='lightblue', alpha=0.5, label='Wind Field')
ax.scatter(x_nodes, y_nodes, s=5, c='gray', alpha=0.3, label='Free nodes')
if obstacles:
    xo, yo = zip(*obstacles)
    ax.scatter(xo, yo, s=30, c='black', marker='s', label='Obstacles')
px_pts, py_pts = zip(*points)
ax.scatter(px_pts, py_pts, s=100, c='blue', marker='o', label='TSP Points', zorder=5)
ax.scatter(tsp_cycle[0][0], tsp_cycle[0][1], s=150, c='green', marker='*', label='Start/End', zorder=6)
line, = ax.plot([], [], linewidth=3, color='red', label='TSP Tour')
point_marker, = ax.plot([], [], 'ro', markersize=8, zorder=7)
ax.axis('equal'); ax.grid(True); ax.legend(loc='upper right')
ax.set_title('Path Planning with Spiral Wind Field (Animation)')
def init(): line.set_data([], []); point_marker.set_data([], []); return line, point_marker
def update(frame):
    if not full_path: return line, point_marker
    cur = full_path[:frame+1]; px, py = zip(*cur)
    line.set_data(px, py); point_marker.set_data([cur[-1][0]], [cur[-1][1]]); return line, point_marker
if full_path and SAVE_ANIMATIONS:
    print("Generating animation...")
    ani = FuncAnimation(fig, update, frames=len(full_path), init_func=init, blit=True, interval=50, repeat=True)
    _save_animation(ani, TSP_ANIMATION, "Animation saved as", "Could not save animation")
elif full_path:
    print("Animacion TSP desactivada (SAVE_ANIMATIONS=False)")
plt.show()
# --- RUTA CON RASTER ---
try:
    import rasterio
    from rasterio.warp import reproject, Resampling, transform as rio_transform
    from rasterio.transform import from_bounds
except ImportError: rasterio = None
def load_raster_as_grid(path, width, height, fallback_crs=None):
    with rasterio.open(path) as ds:
        arr, transform, crs = ds.read(1), ds.transform, ds.crs
        if crs is None and fallback_crs is not None: crs = fallback_crs; print(f"Aviso: {path} no tiene CRS; usando CRS de respaldo {crs}")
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
            arr = ds.read(1, out_shape=(height, width), resampling=Resampling.nearest); transform = ds.transform * ds.transform.scale(ds.width / width, ds.height / height)
        if crs is None: print(f"Aviso: {path} no tiene CRS; se asume EPSG:4326"); crs = dst_crs
        return arr, transform, crs
def raster_latlon_to_grid(lat, lon, transform, crs):
    crs_str = crs if isinstance(crs, str) else (crs.to_string() if crs is not None else "EPSG:4326")
    if crs_str != "EPSG:4326":
        r = rio_transform("EPSG:4326", crs, [lon], [lat])
        lon, lat = r[0][0], r[1][0]
    col, row = (~transform) * (lon, lat)
    return int(round(col)), int(round(ny_cells - 1 - row))
def build_raster_graph(obstacles_grid, elevation_grid):
    h, w = obstacles_grid.shape
    dirs = [(1,0,1.),(-1,0,1.),(0,1,1.),(0,-1,1.)]
    if connectivity == 8:
        dirs += [(1,1,np.sqrt(2)),(1,-1,np.sqrt(2)),(-1,1,np.sqrt(2)),(-1,-1,np.sqrt(2))]
    elev_mean = np.mean(elevation_grid)
    G2 = nx.DiGraph()
    G2.add_nodes_from((x,y) for y in range(h) for x in range(w) if not obstacles_grid[y,x])
    for x,y in G2.nodes:
        eu = float(elevation_grid[y,x])
        for dx,dy,base in dirs:
            nx_,ny_ = x+dx, y+dy
            if 0<=nx_<w and 0<=ny_<h and not obstacles_grid[ny_,nx_]:
                ev = float(elevation_grid[ny_,nx_])
                G2.add_edge((x,y),(nx_,ny_), weight=base+max(0.,ev-eu)*CLIMB_PENALTY+max(0.,(eu+ev)/2-elev_mean)*ELEV_PENALTY)
    return G2
def reconcile_start_end_to_connected_component(graph, start, end):
    if graph.number_of_nodes() == 0: raise ValueError("La grilla no contiene celdas transitables")
    if start in graph and end in graph and nx.has_path(graph, start, end): return start, end, False
    comps = list(nx.connected_components(graph.to_undirected()))
    if not comps: raise ValueError("No hay componentes conectadas en la grilla")
    nearest = lambda nodes, ref: min(nodes, key=lambda n: _sqdist(n, ref))
    pairs = [(nearest(c, start), nearest(c, end)) for c in comps]
    new_start, new_end = min(pairs, key=lambda p: _sqdist(p[0], start) + _sqdist(p[1], end))
    return new_start, new_end, (new_start != start or new_end != end)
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
            print(f"No path between {u} and {v}, skipping segment")
    return full_route
def smooth_route(route, num_points=500, smoothing=2.0):
    try:
        from scipy.interpolate import splprep, splev
    except ImportError:
        print("SciPy no disponible; se omite el suavizado de la ruta"); return route
    if len(route) < 4: return route
    pts = [route[0]]
    for p in route[1:]:
        if p != pts[-1]: pts.append(p)
    if len(pts) < 4: return route
    try:
        xs, ys = zip(*pts)
        tck, _ = splprep([xs, ys], s=smoothing, k=3)
        xs_s, ys_s = splev(np.linspace(0, 1, num_points), tck)
        xs_s[0], ys_s[0] = route[0]; xs_s[-1], ys_s[-1] = route[-1]
        return list(zip(xs_s, ys_s))
    except Exception:
        return route
def _save_raster_fig(arr, title, path, cmap):
    fig, ax = plt.subplots(figsize=(6,4))
    ax.imshow(arr, origin='upper', cmap=cmap); ax.set_title(title); fig.savefig(path, dpi=150); plt.close(fig)
def render_raster_route(obstacles_grid, elevation_grid, full_path, smooth_path, waypoints, start, end):
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.imshow(elevation_grid, origin='lower', cmap='terrain', alpha=0.7,
               extent=(-0.5, nx_cells-0.5, -0.5, ny_cells-0.5))
    obs_y, obs_x = np.where(obstacles_grid)
    ax2.scatter(obs_x, obs_y, c='black', s=25, marker='s', label='ObstÃ¡culos')
    if full_path: px, py = zip(*full_path); ax2.plot(px, py, c='orange', lw=1.0, alpha=0.4, label='Ruta grid')
    if smooth_path: sx, sy = zip(*smooth_path); ax2.plot(sx, sy, c='red', lw=2.5, label='Ruta suavizada')
    if waypoints: wx, wy = zip(*waypoints); ax2.scatter(wx, wy, c='blue', s=50, marker='o', label=f'{len(waypoints)} puntos intermedios')
    ax2.scatter([start[0]],[start[1]], c='green',   s=120, marker='*', label='Inicio')
    ax2.scatter([end[0]],  [end[1]],   c='magenta', s=120, marker='X', label='Fin')
    ax2.set_title('Ruta optimizada con obstÃ¡culos y elevaciÃ³n'); ax2.set_xlabel('Columna'); ax2.set_ylabel('Fila'); ax2.legend(loc='upper right')
    plt.tight_layout(); fig2.savefig(OUTPUT_RASTER_ROUTE, dpi=150); plt.close(fig2)
def ejecutar_ruta_raster():
    if rasterio is None: print("Rasterio no esta disponible; se omite la ruta basada en archivos raster"); return
    obs_file, elev_file = require_file(OBSTACLE_RASTER, "raster de obstaculos"), require_file(ELEVATION_RASTER, "raster de elevacion")
    with rasterio.open(elev_file) as ds_elev: elev_fallback_crs = ds_elev.crs
    elev_arr, elev_transform, elev_crs = load_raster_as_grid(elev_file, nx_cells, ny_cells); elev_arr = np.flipud(elev_arr)
    obs_arr, _, _ = load_raster_as_grid(obs_file, nx_cells, ny_cells, fallback_crs=elev_fallback_crs); obs_arr = np.flipud(obs_arr)
    obstacles_grid = (obs_arr > POP_THRESHOLD).astype(np.uint8)
    print(f"ObstÃ¡culos: {np.sum(obstacles_grid)} celdas | ElevaciÃ³n: {np.min(elev_arr):.0f}â€“{np.max(elev_arr):.0f} m")
    _save_raster_fig(obs_arr, 'Raster ObstÃ¡culos', OBSTACLE_PREVIEW, 'gray'); _save_raster_fig(elev_arr, 'Raster ElevaciÃ³n', ELEVATION_PREVIEW, 'terrain')
    start, end = raster_latlon_to_grid(*START_LATLON, elev_transform, elev_crs), raster_latlon_to_grid(*END_LATLON, elev_transform, elev_crs)
    print(f"Inicio obligatorio (lat,lon): {START_LATLON} -> celda {start}"); print(f"Fin obligatorio (lat,lon): {END_LATLON} -> celda {end}")
    if any(not (0 <= p[0] < nx_cells and 0 <= p[1] < ny_cells) for p in (start, end)):
        raise ValueError("Inicio o fin fuera de la grilla")
    if obstacles_grid[start[1],start[0]] or obstacles_grid[end[1],end[0]]:
        print("Inicio/Fin obligatorios detectados sobre obstaculo; se habilitan esas dos celdas para mantener tus puntos fijos")
    for x, y in (start, end): obstacles_grid[y, x] = 0
    G_raster = build_raster_graph(obstacles_grid, elev_arr)
    start_used, end_used, adjusted = reconcile_start_end_to_connected_component(G_raster, start, end)
    if adjusted: print(f"Ajuste por conectividad: inicio {start} -> {start_used} | fin {end} -> {end_used}")
    try: path = nx.shortest_path(G_raster, start_used, end_used, weight='weight')
    except nx.NetworkXNoPath as e: raise ValueError(f"No existe camino entre inicio y fin ni tras el ajuste de conectividad: {start_used} -> {end_used}") from e
    inter = select_waypoints_along_path(path, WAYPOINT_COUNT); full_route = build_route_with_tsp(G_raster, [start_used] + inter + [end_used])
    heights = [float(elev_arr[y, x]) for x, y in full_route]
    steps = zip(full_route, full_route[1:])
    route_len = sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in steps)
    climb = sum(max(0., b - a) for a, b in zip(heights, heights[1:]))
    main_cost = nx.shortest_path_length(G_raster, start_used, end_used, weight='weight')
    print(f"\n--- RUTA OPTIMIZADA RASTER ---\nInicio: {start_used} | Fin: {end_used}"); print(f"Puntos intermedios objetivo ({WAYPOINT_COUNT}): {inter}"); print(f"Longitud: {route_len:.2f} | Coste: {main_cost:.2f}")
    print(f"ElevaciÃ³n media: {np.mean(heights):.1f} m | Ascenso: {climb:.1f} m")
    smooth = smooth_route(full_route)
    render_raster_route(obstacles_grid, elev_arr, full_route, smooth, inter, start_used, end_used)
    print(f"Ruta guardada en: {OUTPUT_RASTER_ROUTE}")
    # AnimaciÃ³n
    anim_path = smooth or full_route; fig_a, ax_a = plt.subplots(figsize=(10,6))
    ax_a.imshow(elev_arr, origin='lower', cmap='terrain', alpha=0.7,
                extent=(-0.5, nx_cells-0.5, -0.5, ny_cells-0.5))
    obs_y, obs_x = np.where(obstacles_grid)
    ax_a.scatter(obs_x, obs_y, c='black', s=25, marker='s')
    if inter: wx, wy = zip(*inter); ax_a.scatter(wx, wy, c='blue', s=50, marker='o')
    ax_a.scatter([start_used[0]],[start_used[1]], c='green', s=120, marker='*', label='Inicio')
    ax_a.scatter([end_used[0]],  [end_used[1]],   c='red',   s=120, marker='*', label='Fin')
    line_a, = ax_a.plot([], [], c='red', lw=2.5, label='Ruta suavizada'); dot_a, = ax_a.plot([], [], 'ro', markersize=8, zorder=7)
    ax_a.legend(); ax_a.set_title('Ruta Optimizada Raster (AnimaciÃ³n)'); sx, sy = zip(*anim_path)
    def init_a(): line_a.set_data([],[]); dot_a.set_data([],[]); return line_a, dot_a
    def upd_a(f): p = anim_path[min(f, len(anim_path)-1)]; line_a.set_data(sx, sy); dot_a.set_data([p[0]], [p[1]]); return line_a, dot_a
    if SAVE_ANIMATIONS:
        ani_r = FuncAnimation(fig_a, upd_a, frames=len(anim_path), init_func=init_a, blit=True, interval=20, repeat=True); _save_animation(ani_r, RASTER_ANIMATION, "AnimaciÃ³n guardada como", "No se pudo guardar la animacion raster")
    plt.close(fig_a)
ejecutar_ruta_raster()
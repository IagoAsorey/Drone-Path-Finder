"""
Módulo de funciones técnicas para el simulador de drones.
Contiene la lógica de procesamiento de imágenes, cálculo de rutas y generación de gráficos/animaciones.
"""

# Librerías de terceros
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

# Librerías de terceros con carga condicional
try:
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject, transform as rio_transform
except ImportError:
    rasterio = None
try:
    from scipy.interpolate import splev, splprep
except ImportError:
    splev = None
    splprep = None

# Importaciones locales
from config import (
    OUTPUT_DIR, CONNECTIVITY, NX_CELLS, NY_CELLS, CLIMB_PENALTY,
    ELEV_PENALTY, POP_THRESHOLD, WIND_FORCE, SAVE_ANIMATIONS
)


# =====================================================================
# FUNCIONES MATEMÁTICAS Y DE COSTES
# =====================================================================

def _sqdist(a, bounds):
    """Calcula la distancia euclídea al cuadrado entre dos puntos."""
    return (a[0] - bounds[0]) ** 2 + (a[1] - bounds[1]) ** 2

def calculate_wind_field(i, j, nx, ny):
    """Simula un campo de viento en espiral y devuelve los componentes (wx, wy) para una celda dada."""
    cx, cy = nx / 2.0, ny / 2.0
    dx, dy = i - cx, j - cy

    wx = 0.8 * (-dy) + 0.2 * (-dx)
    wy = 0.8 * dx + 0.2 * (-dy)

    norm = np.hypot(wx, wy)

    wx = np.where(norm > 1e-5, wx / norm, 0)
    wy = np.where(norm > 1e-5, wy / norm, 0)

    return wx, wy

def get_wind_cost(u, v, nx, ny):
    """Calcula el coste energético adicional debido al viento.
    Avanzar contra el viento aumenta el coste, avanzar a favor lo reduce."""
    u_arr = np.array(u)
    v_arr = np.array(v)
    direction = v_arr - u_arr
    direction = direction / np.linalg.norm(direction)

    w = calculate_wind_field(u_arr[0], u_arr[1], nx, ny)
    wind_along_path = np.dot(w, direction)
    base_cost = np.linalg.norm(v_arr - u_arr)
    return base_cost * np.exp(-0.5 * wind_along_path)


# =====================================================================
# FUNCIONES GEOESPACIALES (RASTERIO)
# =====================================================================

def load_raster_as_grid(path, width, height, fallback_crs=None):
    """Carga un TIF, lo redimensiona y asegura que tenga un sistema de coordenadas."""
    if rasterio is None:
        raise ImportError("Se requiere 'rasterio' para procesar mapas TIF.")
    
    with rasterio.open(path) as ds:
        arr, transform, crs = ds.read(1), ds.transform, ds.crs

        if crs is None and fallback_crs is not None:
            crs = fallback_crs
            print(f"Aviso: {path} sin CRS; usando respaldo {crs}")

        dst_crs = "EPSG:4326"
        crs_str = crs if isinstance(crs, str) else (crs.to_string() if crs is not None else None)
        
        needs_resize = arr.shape != (height, width)
        needs_reproject = crs_str is not None and crs_str != dst_crs

        if needs_resize or needs_reproject:
            # Calculamos los nuevos límites en el sistema destino
            bounds = rio_transform(
                crs, dst_crs,
                [ds.bounds.left, ds.bounds.right],
                [ds.bounds.bottom, ds.bounds.top]
            )

            dst = np.zeros((height, width), dtype=arr.dtype)
            dst_transform = from_bounds(
                bounds[0][0], bounds[1][0],
                bounds[0][1], bounds[1][1],
                width, height
            )
            
            reproject(
                arr, dst,
                src_transform=transform, src_crs=crs,
                dst_transform=dst_transform, dst_crs=dst_crs,
                resampling=Resampling.nearest,
            )
            arr, transform, crs = dst, dst_transform, dst_crs
        if crs is None:
            crs = dst_crs
        return arr, transform, crs

def latlon_to_grid(lat, lon, transform, crs, ny):
    """Convierte coordenadas GPS a índices de la cuadrícula (col, fila)."""
    crs_str = crs if isinstance(crs, str) else (crs.to_string() if crs is not None else "EPSG:4326")
    if crs_str != "EPSG:4326":
        r = rio_transform("EPSG:4326", crs, [lon], [lat])
        lon, lat = r[0][0], r[1][0]
    col, row = (~transform) * (lon, lat)
    return int(round(col)), int(round(ny - 1 - row))


# =====================================================================
# GRAFOS Y ENRUTAMIENTO
# =====================================================================

def build_raster_graph(obstacles_grid, elevation_grid, connectivity):
    """Construye el grafo aplicando las penalizaciones por subir cuestas (altitud)."""
    h, w = obstacles_grid.shape
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if connectivity == 8:
        dirs += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    elev_mean = np.mean(elevation_grid)
    g2 = nx.DiGraph()
    g2.add_nodes_from((x, y) for y in range(h) for x in range(w) if not obstacles_grid[y, x])
    
    for x, y in g2.nodes:
        eu = float(elevation_grid[y, x])
        for dx, dy in dirs:
            nx_, ny_ = x + dx, y + dy
            if 0 <= nx_ < w and 0 <= ny_ < h and not obstacles_grid[ny_, nx_]:
                ev = float(elevation_grid[ny_, nx_])
                wind_base = get_wind_cost((x, y), (nx_, ny_), w, h)
                coste_total = wind_base + max(0.0, ev - eu) * CLIMB_PENALTY + max(0.0, (eu + ev) / 2 - elev_mean) * ELEV_PENALTY
                g2.add_edge((x, y), (nx_, ny_), weight=coste_total)
    return g2

def reconcile_start_end_to_connected_component(graph, start, end):
    """Ajusta el punto de inicio/fin si cayeron justo encima de una zona poblada."""
    if graph.number_of_nodes() == 0:
        raise ValueError("La grilla no contiene celdas transitables")
    if start in graph and end in graph and nx.has_path(graph, start, end):
        return start, end, False

    comps = list(nx.connected_components(graph.to_undirected()))
    nearest = lambda nodes, ref: min(nodes, key=lambda n: _sqdist(n, ref))
    pairs = [(nearest(c, start), nearest(c, end)) for c in comps]
    new_start, new_end = min(pairs, key=lambda p: _sqdist(p[0], start) + _sqdist(p[1], end))
    return new_start, new_end, True

def select_waypoints_along_path(path, count):
    """Selecciona puntos intermedios equitativos para obligar al dron a patrullar."""
    n = len(path) - 1
    if n <= count:
        return path[1:-1]
    idx = {min(max(1, int(round(i * n / (count + 1)))), n - 1) for i in range(1, count + 1)}
    return [path[i] for i in sorted(idx)]

def build_route_with_tsp(graph, pts):
    """Une los waypoints buscando la ruta más óptima con el Travelling Salesman Problem."""
    full_route = []
    for u, v in zip(pts[:-1], pts[1:]):
        try:
            seg = nx.shortest_path(graph, u, v, weight="weight")
            full_route.extend(seg[1:] if full_route else seg)
        except nx.NetworkXNoPath:
            pass
    return full_route

def smooth_route(route, num_points=500, smoothing=2.0):
    """Convierte los movimientos rectos y cuadrados en curvas suaves de vuelo (Splines)."""
    if splprep is None or len(route) < 4:
        return route
    pts = [route[0]]
    for p in route[1:]:
        if p != pts[-1]:
            pts.append(p)
    if len(pts) < 4:
        return route

    try:
        xs, ys = zip(*pts)
        tck, _ = splprep([xs, ys], s=smoothing, k=3)
        xs_s, ys_s = splev(np.linspace(0, 1, num_points), tck)
        xs_s[0], ys_s[0] = route[0]
        xs_s[-1], ys_s[-1] = route[-1]
        return list(zip(xs_s, ys_s))
    except Exception:
        return route


# =====================================================================
# FUNCIÓN PRINCIPAL DEL MOTOR (LA QUE LLAMA MAIN.PY)
# =====================================================================

def process_city(city_id, conf):
    """Ejecuta el flujo completo para una ciudad: carga de datos, 
    búsqueda de ruta óptima y generación de archivos de salida."""
    print("\n========================================")
    print(f" Iniciando procesamiento para: {conf['label']}")
    print("========================================")
    
    # Archivos de salida en la carpeta /resultados
    output_png = OUTPUT_DIR / f"ruta_{city_id}.png"
    output_gif = OUTPUT_DIR / f"animacion_{city_id}.gif"

    # Cargar rasters
    print("  -> Cargando mapas TIF de altitud y población...")
    with rasterio.open(conf["elevation_raster"]) as ds_elev:
        elev_crs = ds_elev.crs

    elev_arr, elev_trans, elev_crs = load_raster_as_grid(conf["elevation_raster"], NX_CELLS, NY_CELLS)
    elev_arr = np.flipud(elev_arr)

    obs_arr, _, _ = load_raster_as_grid(conf["obstacle_raster"], NX_CELLS, NY_CELLS, fallback_crs=elev_crs)
    obs_arr = np.flipud(obs_arr)

    # Rejilla de obstáculos basada en la población
    obstacles_grid = (obs_arr > POP_THRESHOLD).astype(np.uint8)

    # Ubicar puntos de inicio y fin reales en la matriz
    start_lat, start_lon = conf["start_latlon"]
    end_lat, end_lon = conf["end_latlon"]
    
    start = latlon_to_grid(start_lat, start_lon, elev_trans, elev_crs, NY_CELLS)
    end = latlon_to_grid(end_lat, end_lon, elev_trans, elev_crs, NY_CELLS)

    # Forzar que inicio y fin sean transitables
    for x, y in (start, end):
        if 0 <= x < NX_CELLS and 0 <= y < NY_CELLS:
            obstacles_grid[y, x] = 0

    # Construir el Grafo
    print("  -> Construyendo red de navegación y evaluando vientos...")
    G = build_raster_graph(obstacles_grid, elev_arr, CONNECTIVITY)
    start_u, end_u, _ = reconcile_start_end_to_connected_component(G, start, end)

    # Calcular Ruta
    print("  -> Calculando la ruta óptima esquivando población y desniveles...")
    try:
        path = nx.shortest_path(G, start_u, end_u, weight="weight")
    except nx.NetworkXNoPath:
        print("  Imposible encontrar una ruta hasta el destino.")
        return

    waypoints = select_waypoints_along_path(path, conf["waypoint_count"])
    full_route = build_route_with_tsp(G, [start_u] + waypoints + [end_u])
    smooth = smooth_route(full_route)

    # Renderizar Imagen PNG
    print("  -> Generando visualizaciones del vuelo...")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(elev_arr, origin="lower", cmap="terrain", alpha=0.7, extent=(-0.5, NX_CELLS - 0.5, -0.5, NY_CELLS - 0.5))
    
    obs_y, obs_x = np.where(obstacles_grid)
    ax.scatter(obs_x, obs_y, c="black", s=25, marker="s", label="Población (Obstáculo)")

    # ---> INICIO DEL CÓDIGO DEL VIENTO VISUAL <---
    # Creamos una malla (grid) para representar las flechas del viento
    y_grid, x_grid = np.mgrid[0:NY_CELLS, 0:NX_CELLS]
    u_wind, v_wind = calculate_wind_field(x_grid, y_grid, NX_CELLS, NY_CELLS)
    
    # Dibujamos las flechas (quiver plot)
    ax.quiver(x_grid, y_grid, u_wind, v_wind, color='white', alpha=0.4, scale=30)
    # ---> FIN DEL CÓDIGO DEL VIENTO VISUAL <---
    
    if full_route:
        px, py = zip(*full_route)
        ax.plot(px, py, c="orange", lw=1.0, alpha=0.4, label="Ruta en Red")
    if smooth:
        sx, sy = zip(*smooth)
        ax.plot(sx, sy, c="red", lw=2.5, label="Ruta Suavizada")
    if waypoints:
        wx, wy = zip(*waypoints)
        ax.scatter(wx, wy, c="blue", s=50, marker="o", label="Puntos Intermedios")
        
    ax.scatter([start_u[0]], [start_u[1]], c="green", s=120, marker="*", label="Inicio")
    ax.scatter([end_u[0]], [end_u[1]], c="magenta", s=120, marker="X", label="Fin")
    
    ax.set_title(f"Ruta Optimizada - {conf['label']}")
    ax.legend(loc="upper right")
    fig.savefig(output_png, dpi=150)
    plt.close(fig)

    # Renderizar GIF Animado
    if SAVE_ANIMATIONS:
        print("  -> Generando GIF animado del vuelo...")
        anim_path = smooth or full_route
        fig_a, ax_a = plt.subplots(figsize=(10, 6))
        ax_a.imshow(elev_arr, origin="lower", cmap="terrain", alpha=0.7, extent=(-0.5, NX_CELLS - 0.5, -0.5, NY_CELLS - 0.5))
        ax_a.scatter(obs_x, obs_y, c="black", s=25, marker="s")
        
        ax_a.scatter([start_u[0]], [start_u[1]], c="green", s=120, marker="*", label="Inicio")
        ax_a.scatter([end_u[0]], [end_u[1]], c="magenta", s=120, marker="X", label="Fin")

        # Dibujamos las flechas del viento en la animación también
        Q = ax_a.quiver(x_grid, y_grid, u_wind, v_wind, color='white', alpha=0.4, scale=30)

        line_a, = ax_a.plot([], [], c="red", lw=2.5, label="Trayectoria de Dron")
        dot_a, = ax_a.plot([], [], "ro", markersize=8, zorder=7)
        ax_a.legend()
        ax_a.set_title(f"Simulación de Vuelo - {conf['label']}")
        
        sx_a, sy_a = zip(*anim_path)

        def init():
            line_a.set_data([], [])
            dot_a.set_data([], [])
            return line_a, dot_a

        def update(f):
            p = anim_path[min(f, len(anim_path) - 1)]
            line_a.set_data(sx_a, sy_a)
            dot_a.set_data([p[0]], [p[1]])
            
            cx = NX_CELLS / 2.0
            cy = NY_CELLS / 2.0

            angle = f * 0.01 
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)

            dx = x_grid - cx
            dy = y_grid - cy
            x_rot = cx + (dx * cos_a - dy * sin_a)
            y_rot = cy + (dx * sin_a + dy * cos_a)

            u_rot = u_wind * cos_a - v_wind * sin_a
            v_rot = u_wind * sin_a + v_wind * cos_a

            Q.set_offsets(np.column_stack([x_rot.ravel(), y_rot.ravel()]))
            Q.set_UVC(u_rot, v_rot)

            return line_a, dot_a, Q

        ani = FuncAnimation(fig_a, update, frames=len(anim_path), init_func=init, blit=True, interval=20)
        
        try:
            ani.save(output_gif, writer=PillowWriter(fps=20))
        except Exception as e:
            print(f"  Error al guardar el GIF: {e}")
        plt.close(fig_a)

    print("========================================")
    print(f" {conf['label']} finalizado con éxito.")
    print("========================================")

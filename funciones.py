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
    OUTPUT_DIR, CONNECTIVITY, NX_CELLS, NY_CELLS,
    CLIMB_PENALTY, ELEV_PENALTY, POP_THRESHOLD, SAVE_ANIMATIONS,
    WIND_FORCE, WIND_TYPE, WIND_SPIN_DIR, WIND_VECTOR,
    EMERGY_LANDING_MAX_DIST, EMERGY_LANDING_MAX_SLOPE, EMERGY_LANDING_MAX_POP,
)

# =====================================================================
# FUNCIONES MATEMÁTICAS Y DE COSTES
# =====================================================================

def _calc_sq_dist(a, bounds):
    """Calcula la distancia euclídea al cuadrado entre dos puntos."""
    return (a[0] - bounds[0]) ** 2 + (a[1] - bounds[1]) ** 2

def gen_wind_field(i, j, nx, ny):
    """Simula el campo de viento y devuelve los componentes (wx, wy) para una celda dada."""
    if WIND_TYPE == "uniforme":
        wx = np.full_like(i, WIND_VECTOR[0], dtype=float)
        wy = np.full_like(j, WIND_VECTOR[1], dtype=float)
    else:  # Circular
        wx = 0.8 * ((-j+(ny/2.0)) * WIND_SPIN_DIR) + 0.2 * ((-i+(nx/2.0)))
        wy = 0.8 * ((i-(nx/2.0)) * WIND_SPIN_DIR) + 0.2 * ((-j+(ny/2.0)))
    norm = np.hypot(wx, wy)
    wx = np.where(norm > 1e-5, wx / norm, 0)
    wy = np.where(norm > 1e-5, wy / norm, 0)
    return wx, wy

def find_emergency_landing_zones(route, elev_arr, obs_arr):
    """Busca zonas de aterrizaje de emergencia cerca de la ruta planificada."""
    ny, nx = elev_arr.shape
    landing_zones = []
    checked = set()
    # Recorremos cada punto de la ruta
    for rx_float, ry_float in route:
        rx, ry = int(round(rx_float)), int(round(ry_float))
        # Buscamos en un "cuadrado" de tamaño max_dist alrededor del dron
        for dy in range(-EMERGY_LANDING_MAX_DIST, EMERGY_LANDING_MAX_DIST + 1):
            for dx in range(-EMERGY_LANDING_MAX_DIST, EMERGY_LANDING_MAX_DIST + 1):
                x, y = rx + dx, ry + dy
                if (x, y) in checked:
                    continue
                checked.add((x, y))
                # Si está dentro del mapa
                if 0 <= x < nx and 0 <= y < ny:
                    # Población estrictamente igual a 0
                    if obs_arr[y, x] > EMERGY_LANDING_MAX_POP:
                        continue
                    # Terreno más o menos plano
                    local_elevs = []
                    for ny_n in range(max(0, y-1), min(ny, y+2)):
                        for nx_n in range(max(0, x-1), min(nx, x+2)):
                            local_elevs.append(elev_arr[ny_n, nx_n])
                    # Si la diferencia entre el punto más alto y el más bajo de ese 3x3 es aceptable:
                    if max(local_elevs) - min(local_elevs) <= EMERGY_LANDING_MAX_SLOPE:
                        landing_zones.append((x, y))
    return landing_zones


# =====================================================================
# FUNCIONES GEOESPACIALES (RASTERIO)
# =====================================================================

def load_raster_grid(path, width, height, fallback_crs=None):
    """Carga un TIF, lo redimensiona y asegura que tenga un sistema de coordenadas."""
    if rasterio is None:
        raise ImportError("Se requiere 'rasterio' para procesar mapas TIF.")
    dst_crs = "EPSG:4326"
    # Extraer datos crudos rápidamente y cerrar el archivo
    with rasterio.open(path) as ds:
        arr = ds.read(1)
        transform = ds.transform
        src_crs = ds.crs
        src_bounds = ds.bounds
    # Resolver el CRS original
    if src_crs is None:
        src_crs = fallback_crs
        if src_crs is not None:
            print(f"  Aviso: {path} sin CRS; usando respaldo {src_crs}")
    src_crs_str = src_crs if isinstance(src_crs, str) else (src_crs.to_string() if src_crs is not None else None)
    # Evaluar y aplicar transformaciones (redimensionado/reproyección)
    needs_resize = arr.shape != (height, width)
    needs_reproject = src_crs_str is not None and src_crs_str != dst_crs
    if needs_resize or needs_reproject:
        # Calculamos nuevos límites y malla
        bounds = rio_transform(
            src_crs, dst_crs,
            [src_bounds.left, src_bounds.right],
            [src_bounds.bottom, src_bounds.top]
        )
        dst_transform = from_bounds(
            bounds[0][0], bounds[1][0],
            bounds[0][1], bounds[1][1],
            width, height
        )    
        dst_arr = np.zeros((height, width), dtype=arr.dtype)
        # Reproyecta
        reproject(
            source=arr, destination=dst_arr,
            src_transform=transform, src_crs=src_crs,
            dst_transform=dst_transform, dst_crs=dst_crs,
            resampling=Resampling.nearest,
        )
        return dst_arr, dst_transform, dst_crs
    # Si no requirió cambios, garantizamos que devuelve la estructura esperada
    final_crs = src_crs if src_crs is not None else dst_crs
    return arr, transform, final_crs

def gps_to_grid(lat, lon, transform, ny):
    """Convierte coordenadas GPS a índices de la cuadrícula (col, fila)."""
    col, row = (~transform) * (lon, lat)
    return int(round(col)), int(round(ny - 1 - row))


# =====================================================================
# GRAFOS Y ENRUTAMIENTO
# =====================================================================

def build_nav_graph(obstacles_grid, elevation_grid, connectivity):
    """Construye el grafo aplicando las penalizaciones por subir cuestas (altitud)."""
    h, w = obstacles_grid.shape
    # Configura direcciones de movimiento
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if connectivity == 8:
        dirs += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    # Precalcula variables globales para el coste de viento y altitud   
    y_grid, x_grid = np.mgrid[0:h, 0:w]
    u_wind, v_wind = gen_wind_field(x_grid, y_grid, w, h)
    elev_mean = np.mean(elevation_grid)
    # Inicializa el grafo y agrega nodos transitables
    g2 = nx.DiGraph()
    g2.add_nodes_from((x, y) for y in range(h) for x in range(w) if not obstacles_grid[y, x])
    # Construye las conexiones evaluando costes
    for x, y in g2.nodes:
        eu = float(elevation_grid[y, x])
        wx = u_wind[y, x]
        wy = v_wind[y, x]
        for dx, dy in dirs:
            nx_, ny_ = x + dx, y + dy
            # Verificar si el vecino está dentro del mapa y no es un obstáculo
            if 0 <= nx_ < w and 0 <= ny_ < h and not obstacles_grid[ny_, nx_]:
                ev = float(elevation_grid[ny_, nx_])
                # Coste del viento
                dist_base = np.hypot(dx, dy)
                dir_x = dx / dist_base
                dir_y = dy / dist_base
                wind_along = wx * dir_x + wy * dir_y
                wind_cost = dist_base * np.exp(-WIND_FORCE * wind_along)
                # Coste de altitud
                climb_cost = max(0.0, ev - eu) * CLIMB_PENALTY
                alt_cost = max(0.0, (eu + ev) / 2 - elev_mean) * ELEV_PENALTY
                # Coste total
                coste_total = dist_base + wind_cost + climb_cost + alt_cost
                g2.add_edge((x, y), (nx_, ny_), weight=coste_total)
    return g2

def snap_to_valid_nodes(graph, start, end):
    """Ajusta el punto de inicio/fin si cayeron justo encima de una zona poblada."""
    if graph.number_of_nodes() == 0:
        raise ValueError("La grilla no contiene celdas transitables")
    if start in graph and end in graph and nx.has_path(graph, start, end):
        return start, end, False
    # Si alguno de los puntos no es válido, buscamos el nodo más cercano en cada componente conexa
    comps = list(nx.connected_components(graph.to_undirected()))
    nearest = lambda nodes, ref: min(nodes, key=lambda n: _calc_sq_dist(n, ref))
    pairs = [(nearest(c, start), nearest(c, end)) for c in comps]
    new_start, new_end = min(pairs, key=lambda p: _calc_sq_dist(p[0], start) + _calc_sq_dist(p[1], end))
    return new_start, new_end, True

def sample_waypoints(path, count):
    """Selecciona puntos intermedios equitativos para obligar al dron a patrullar."""
    n = len(path) - 1
    if n <= count:
        return path[1:-1]
    idx = {min(max(1, int(round(i * n / (count + 1)))), n - 1) for i in range(1, count + 1)}
    return [path[i] for i in sorted(idx)]

def connect_waypoints(graph, pts):
    """Une los waypoints buscando la ruta más óptima con el Travelling Salesman Problem."""
    full_route = []
    for u, v in zip(pts[:-1], pts[1:]):
        try:
            seg = nx.shortest_path(graph, u, v, weight="weight")
            full_route.extend(seg[1:] if full_route else seg)
        except nx.NetworkXNoPath:
            pass
    return full_route

def smooth_path(route, num_points=500, smoothing=2.0):
    """Convierte los movimientos rectos y cuadrados en curvas suaves de vuelo (Splines)."""
    if splprep is None or len(route) < 4:
        return route
    pts = [route[0]]
    for p in route[1:]:
        if p != pts[-1]:
            pts.append(p)
    if len(pts) < 4:
        return route
    # Aseguramos que el primer y último punto sean exactamente los mismos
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
# FUNCIÓN PRINCIPAL DEL MOTOR
# =====================================================================

def simulate_city_flight(city_id, conf):
    """Ejecuta el flujo completo para una ciudad: carga de datos, 
    búsqueda de ruta óptima y generación de archivos de salida."""
    print("\n========================================")
    print(f" Iniciando procesamiento para: {conf['label']}")
    print("========================================")
    
    # Configuración de archivos 
    # Archivos de salida en la carpeta /resultados
    output_png = OUTPUT_DIR / f"ruta_{city_id}.png"
    output_gif = OUTPUT_DIR / f"animacion_{city_id}.gif"

    # Carga de mapas
    print("  -> Cargando mapas TIF de altitud y población...")
    # Altitud
    with rasterio.open(conf["elevation_raster"]) as ds_elev:
        elev_crs = ds_elev.crs
    elev_arr, elev_trans, elev_crs = load_raster_grid(conf["elevation_raster"], NX_CELLS, NY_CELLS)
    elev_arr = np.flipud(elev_arr)
    # Obstaculos, población
    obs_arr, _, _ = load_raster_grid(conf["obstacle_raster"], NX_CELLS, NY_CELLS, fallback_crs=elev_crs)
    obs_arr = np.flipud(obs_arr)
    obstacles_grid = (obs_arr > POP_THRESHOLD).astype(np.uint8)

    # Conversión de coordenadas GPS a matriz
    start_lat, start_lon = conf["start_latlon"]
    end_lat, end_lon = conf["end_latlon"]
    start = gps_to_grid(start_lat, start_lon, elev_trans, NY_CELLS)
    end = gps_to_grid(end_lat, end_lon, elev_trans, NY_CELLS)
    # Forzar que inicio y fin sean transitables
    for x, y in (start, end):
        if 0 <= x < NX_CELLS and 0 <= y < NY_CELLS:
            obstacles_grid[y, x] = 0

    # Zonas de exclusión aérea (no-fly zones)
    no_fly_x, no_fly_y = [], []
    if "no_fly_zones" in conf:
        for p1, p2 in conf["no_fly_zones"]:
            x1, y1 = gps_to_grid(p1[0], p1[1], elev_trans, NY_CELLS)
            x2, y2 = gps_to_grid(p2[0], p2[1], elev_trans, NY_CELLS)
            num_steps = int(max(abs(x2 - x1), abs(y2 - y1))) + 1
            x_vals = np.linspace(x1, x2, num_steps).round().astype(int)
            y_vals = np.linspace(y1, y2, num_steps).round().astype(int)
            grosor = 0
            for px, py in zip(x_vals, y_vals):
                for dy in range(-grosor, grosor + 1):
                    for dx in range(-grosor, grosor + 1):
                        nx_nf = px + dx
                        ny_nf = py + dy
                        # Verificamos que caiga dentro del mapa
                        if 0 <= nx_nf < NX_CELLS and 0 <= ny_nf < NY_CELLS:
                            # Comprobamos si no está marcado ya (evita pintar el mismo punto varias veces)
                            if obstacles_grid[ny_nf, nx_nf] != 1:
                                obstacles_grid[ny_nf, nx_nf] = 1 # Convertir en muro total
                                no_fly_x.append(nx_nf)
                                no_fly_y.append(ny_nf)

    # Calculo de ruta
    print("  -> Construyendo red de navegación y evaluando vientos...")
    G = build_nav_graph(obstacles_grid, elev_arr, CONNECTIVITY)
    start_u, end_u, _ = snap_to_valid_nodes(G, start, end)
    print("  -> Calculando la ruta óptima esquivando población y desniveles...")
    try:
        path = nx.shortest_path(G, start_u, end_u, weight="weight")
    except nx.NetworkXNoPath:
        print("  Imposible encontrar una ruta hasta el destino.")
        return
    # Muestrear, conectar y suavizar la trayectoria final
    waypoints = sample_waypoints(path, conf["waypoint_count"])
    full_route = connect_waypoints(G, [start_u] + waypoints + [end_u])
    smooth = smooth_path(full_route)
    # Pre-calcular malla de viento
    y_grid, x_grid = np.mgrid[0:NY_CELLS, 0:NX_CELLS]
    u_wind, v_wind = gen_wind_field(x_grid, y_grid, NX_CELLS, NY_CELLS)
    # Buscando zonas de aterrizaje de emergencia
    anim_path = smooth or full_route
    print("  -> Buscando zonas de aterrizaje de emergencia...")
    landing_zones = find_emergency_landing_zones(anim_path, elev_arr, obs_arr)

    # Renderizar Imagen PNG
    print("  -> Generando visualizaciones del vuelo...")
    fig, ax = plt.subplots(figsize=(10, 6))
    # Capas base: Terreno, Obstáculos y Viento
    im = ax.imshow(elev_arr, origin="lower", cmap="terrain", alpha=0.7, extent=(-0.5, NX_CELLS - 0.5, -0.5, NY_CELLS - 0.5))
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Altitud (m)')
    obs_y, obs_x = np.where(obstacles_grid)
    ax.quiver(x_grid, y_grid, u_wind, v_wind, color='white', alpha=0.4, scale=30)
    ax.scatter(obs_x, obs_y, c="black", s=25, marker="s", label="Población")
    # Marcadores de inicio y fin
    ax.scatter([start_u[0]], [start_u[1]], c="magenta", s=120, marker="*", label="Aeropuerto")
    ax.scatter([end_u[0]], [end_u[1]], c="magenta", s=120, marker="X", label="Hospital")
    # Capas de ruta, puntos y dron
    if waypoints:
        wx, wy = zip(*waypoints)
        ax.scatter(wx, wy, c="orange", s=50, marker="o", label="Puntos Interm.")
    if no_fly_x:
        ax.scatter(no_fly_x, no_fly_y, c="red", s=35, marker="s", label="Zonas de Exclusión", zorder=4)
    # Pintamos las zonas de emergencia con triángulos de color cian
    if landing_zones:
        lz_x, lz_y = zip(*landing_zones)
        ax.scatter(lz_x, lz_y, c="green", s=35, marker="s", label="Zonas de Emergencia", zorder=3)
    if smooth:
        sx, sy = zip(*smooth)
        ax.plot(sx, sy, c="red", lw=2.5, label="Ruta")
    # Detalles finales del gráfico
    ax.legend(loc="lower right")
    ax.set_title(f"Ruta de Vuelo - {conf['label']}")
    fig.savefig(output_png, dpi=150)
    plt.close(fig)

    # Renderizar GIF Animado
    if SAVE_ANIMATIONS:
        print("  -> Generando GIF animado del vuelo...")
        anim_path = smooth or full_route
        fig_a, ax_a = plt.subplots(figsize=(10, 6))
        # Fondo y marcadores estáticos
        im_a = ax_a.imshow(elev_arr, origin="lower", cmap="terrain", alpha=0.7, extent=(-0.5, NX_CELLS - 0.5, -0.5, NY_CELLS - 0.5))
        cbar_a = fig_a.colorbar(im_a, ax=ax_a, shrink=0.8)
        cbar_a.set_label('Altitud (m)')
        ax_a.scatter(obs_x, obs_y, c="black", s=25, marker="s", label="Población")
        ax_a.scatter([start_u[0]], [start_u[1]], c="magenta", s=120, marker="*", label="Aeropuerto")
        ax_a.scatter([end_u[0]], [end_u[1]], c="magenta", s=120, marker="X", label="Hospital")
        if waypoints:
            wx, wy = zip(*waypoints)
            ax_a.scatter(wx, wy, c="orange", s=50, marker="o", label="Puntos Interm.")
        if no_fly_x:
            ax_a.scatter(no_fly_x, no_fly_y, c="red", s=35, marker="s", label="Zonas de Exclusión", zorder=4)
        if landing_zones:
            lz_x, lz_y = zip(*landing_zones)
            ax_a.scatter(lz_x, lz_y, c="green", s=30, marker="s", label="Zonas de Emergencia", zorder=3)
        ax_a.quiver(x_grid, y_grid, u_wind, v_wind, color='white', alpha=0.4, scale=30)
        # Elementos dinámicos
        line_a, = ax_a.plot([], [], c="red", lw=2.5, label="Ruta")
        dot_a, = ax_a.plot([], [], "ro", markersize=8, zorder=7)
        ax_a.legend(loc="lower right")
        ax_a.set_title(f"Simulación de Vuelo - {conf['label']}")
        sx_a, sy_a = zip(*anim_path)
        # Fuciones de animación
        def init():
            """Inicializa los datos de la animación dejando la línea de ruta y el dron vacíos."""
            line_a.set_data([], [])
            dot_a.set_data([], [])
            return line_a, dot_a
        def update(f):
            """Se ejecuta en cada frame, actualizando el dron y la línea de ruta."""
            p = anim_path[min(f, len(anim_path) - 1)]
            line_a.set_data(sx_a, sy_a)
            dot_a.set_data([p[0]], [p[1]])
            return line_a, dot_a
        # Crear animación
        ani = FuncAnimation(fig_a, update, frames=len(anim_path), init_func=init, blit=True, interval=20)
        # Guardar animación
        try:
            ani.save(output_gif, writer=PillowWriter(fps=20))
        except Exception as e:
            print(f"  Error al guardar el GIF: {e}")
        plt.close(fig_a)

    print("========================================")
    print(f" {conf['label']} finalizado con éxito.")
    print("========================================")

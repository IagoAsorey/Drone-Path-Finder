import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SCRIPT_DIR = Path(__file__).resolve().parent


def resource_path(filename):
    """Construyo una ruta relativa al directorio del script."""
    return SCRIPT_DIR / filename

# -----------------------------
# DEFINO PARAMETROS COMPARTIDOS
# -----------------------------
NX_CELLS = 45
NY_CELLS = 30
CONNECTIVITY = 4
A = 3.0
POP_THRESHOLD = 20
ELEV_PENALTY = 0.005
CLIMB_PENALTY = 0.5
SAVE_ANIMATIONS = True

CITY_CONFIG = {
    "coruna": {
        "label": "Coruna",
        "obstacle_raster": resource_path("poblaciones/poblacion coruña.tif"),
        "elevation_raster": resource_path("elevaciones/elevacion coruña.tif"),
        "start_latlon": (43.3044, -8.3775904),
        "end_latlon": (43.3446688, -8.3889104),
        "waypoint_count": 6,
    },
    "santiago": {
        "label": "Santiago",
        "obstacle_raster": resource_path("poblaciones/poblacion santiago.tif"),
        "elevation_raster": resource_path("elevaciones/elevacion santiago.tif"),
        "start_latlon": (42.89285, -8.42089),
        "end_latlon": (42.86841, -8.56752),
        "waypoint_count": 14,
    },
    "vigo": {
        "label": "Vigo",
        "obstacle_raster": resource_path("poblaciones/poblacion vigo.tif"),
        "elevation_raster": resource_path("elevaciones/elevacion vigo.tif"),
        "start_latlon": (42.22216, -8.63212),
        "end_latlon": (42.1879648, -8.7139768),
        "waypoint_count": 9,
    },
}


def city_key(raw_city):
    """Normalizo la ciudad y acepto tanto coruna como coruña."""
    city = raw_city.strip().lower()
    if city == "coruña":
        return "coruna"
    return city


def city_outputs(city):
    """Preparo rutas de salida y me aseguro de que exista la carpeta."""
    out_dir = resource_path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "route_png": out_dir / f"ruta_{city}.png",
        "obstacle_preview": out_dir / f"obstaculos_{city}_raster.png",
        "elevation_preview": out_dir / f"elevacion_{city}_raster.png",
        "raster_animation": out_dir / f"tsp_path_{city}_animation.gif",
    }


def require_file(path, description):
    """Valido que exista el archivo de entrada y lo devuelvo como Path."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"No se encontro {description}: {p}")
    return p


def _sqdist(a, b):
    """Calculo la distancia euclidea al cuadrado entre dos puntos 2D."""
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _save_animation(ani, output_path, ok_prefix, err_prefix):
    """Guardo la animacion en disco y evito que un fallo detenga todo."""
    try:
        ani.save(output_path, writer=PillowWriter(fps=20))
        print(f"{ok_prefix} {output_path}")
    except Exception as e:
        print(f"{err_prefix}: {e}")


def wind_field(i, j, nx_cells, ny_cells):
    """
    Genero un campo de viento en espiral.
    Devuelvo el vector de viento (wx, wy) en la celda (i, j).
    """
    cx, cy = nx_cells / 2.0, ny_cells / 2.0
    dx, dy = i - cx, j - cy

    tx, ty = -dy, dx
    rx, ry = -dx, -dy

    wx = 0.8 * tx + 0.2 * rx
    wy = 0.8 * ty + 0.2 * ry

    norm = np.hypot(wx, wy)
    if norm > 1e-5:
        wx = (wx / norm) * A
        wy = (wy / norm) * A

    return np.array([wx, wy])


def weight_func(u, v, nx_cells, ny_cells):
    """
    Calculo el coste de una arista incluyendo el viento.
    Hago que el coste suba si avanzo contra el viento
    y baje si avanzo a favor.
    """
    u = np.array(u)
    v = np.array(v)
    direction = v - u
    direction = direction / np.linalg.norm(direction)

    w = wind_field(u[0], u[1], nx_cells, ny_cells)
    wind_along_path = np.dot(w, direction)
    base_cost = np.linalg.norm(v - u)
    return base_cost * np.exp(-0.5 * wind_along_path)


try:
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject, transform as rio_transform
except ImportError:
    rasterio = None


def load_raster_as_grid(path, width, height, fallback_crs=None):
    """Cargo un raster y lo ajusto a la grilla objetivo."""
    with rasterio.open(path) as ds:
        arr, transform, crs = ds.read(1), ds.transform, ds.crs
        if crs is None and fallback_crs is not None:
            crs = fallback_crs
            print(f"Aviso: {path} no tiene CRS; usando CRS de respaldo {crs}")

        dst_crs = "EPSG:4326"
        crs_str = (
            crs
            if isinstance(crs, str)
            else (crs.to_string() if crs is not None else None)
        )
        needs_resize = arr.shape != (height, width)
        needs_reproject = crs_str is not None and crs_str != dst_crs

        if needs_resize or needs_reproject:
            b = rio_transform(
                crs,
                dst_crs,
                [ds.bounds.left, ds.bounds.right],
                [ds.bounds.bottom, ds.bounds.top],
            )
            dst = np.zeros((height, width), dtype=arr.dtype)
            dst_transform = from_bounds(
                b[0][0],
                b[1][0],
                b[0][1],
                b[1][1],
                width,
                height,
            )
            reproject(
                arr,
                dst,
                src_transform=transform,
                src_crs=crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.nearest,
            )
            arr, transform, crs = dst, dst_transform, dst_crs

        if crs is None:
            print(f"Aviso: {path} no tiene CRS; se asume EPSG:4326")
            crs = dst_crs
        return arr, transform, crs


def raster_latlon_to_grid(lat, lon, transform, crs, ny_cells):
    """Convierto coordenadas WGS84 a coordenadas de la grilla raster."""
    crs_str = (
        crs
        if isinstance(crs, str)
        else (crs.to_string() if crs is not None else "EPSG:4326")
    )
    if crs_str != "EPSG:4326":
        r = rio_transform("EPSG:4326", crs, [lon], [lat])
        lon, lat = r[0][0], r[1][0]
    col, row = (~transform) * (lon, lat)
    return int(round(col)), int(round(ny_cells - 1 - row))


def grid_to_latlon(x, y, transform, crs, ny_cells):
    """Convierto coordenadas de grilla (x, y) a latitud/longitud WGS84."""
    row = ny_cells - 1 - y
    lon, lat = transform * (x + 0.5, row + 0.5)
    crs_str = (
        crs
        if isinstance(crs, str)
        else (crs.to_string() if crs is not None else "EPSG:4326")
    )
    if crs_str != "EPSG:4326":
        r = rio_transform(crs, "EPSG:4326", [lon], [lat])
        lon, lat = r[0][0], r[1][0]
    return lat, lon


def grid_path_to_latlon(path, transform, crs, ny_cells):
    """Convierto una secuencia de puntos de grilla a listas (latitudes, longitudes)."""
    if not path:
        return [], []
    lats, lons = zip(
        *(grid_to_latlon(x, y, transform, crs, ny_cells) for x, y in path)
    )
    return list(lats), list(lons)


def grid_extent_latlon(transform, crs, width, height):
    """Calculo el extent geográfico para imshow en formato [lon_min, lon_max, lat_min, lat_max]."""
    left, top = transform * (0, 0)
    right, bottom = transform * (width, height)

    corners = [(left, top), (left, bottom), (right, top), (right, bottom)]
    crs_str = (
        crs
        if isinstance(crs, str)
        else (crs.to_string() if crs is not None else "EPSG:4326")
    )
    if crs_str != "EPSG:4326":
        lons, lats = zip(*corners)
        lons_t, lats_t = rio_transform(crs, "EPSG:4326", list(lons), list(lats))
        corners = list(zip(lons_t, lats_t))

    lons, lats = zip(*corners)
    return min(lons), max(lons), min(lats), max(lats)


def build_raster_graph(obstacles_grid, elevation_grid, connectivity):
    """Construyo un grafo dirigido con pesos por viento y elevacion."""
    h, w = obstacles_grid.shape
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if connectivity == 8:
        dirs += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    elev_mean = np.mean(elevation_grid)
    g2 = nx.DiGraph()
    g2.add_nodes_from(
        (x, y)
        for y in range(h)
        for x in range(w)
        if not obstacles_grid[y, x]
    )
    for x, y in g2.nodes:
        eu = float(elevation_grid[y, x])
        for dx, dy in dirs:
            nx_, ny_ = x + dx, y + dy
            if 0 <= nx_ < w and 0 <= ny_ < h and not obstacles_grid[ny_, nx_]:
                ev = float(elevation_grid[ny_, nx_])
                wind_base = weight_func((x, y), (nx_, ny_), w, h)
                g2.add_edge(
                    (x, y),
                    (nx_, ny_),
                    weight=(
                        wind_base
                        + max(0.0, ev - eu) * CLIMB_PENALTY
                        + max(0.0, (eu + ev) / 2 - elev_mean) * ELEV_PENALTY
                    ),
                )
    return g2


def reconcile_start_end_to_connected_component(graph, start, end):
    """Ajusto inicio y fin al componente conectado mas cercano si hace falta."""
    if graph.number_of_nodes() == 0:
        raise ValueError("La grilla no contiene celdas transitables")
    if start in graph and end in graph and nx.has_path(graph, start, end):
        return start, end, False

    comps = list(nx.connected_components(graph.to_undirected()))
    if not comps:
        raise ValueError("No hay componentes conectadas en la grilla")

    def nearest(nodes, ref):
        return min(nodes, key=lambda n: _sqdist(n, ref))

    pairs = [(nearest(c, start), nearest(c, end)) for c in comps]
    new_start, new_end = min(
        pairs,
        key=lambda p: _sqdist(p[0], start) + _sqdist(p[1], end),
    )
    return new_start, new_end, (new_start != start or new_end != end)


def select_waypoints_along_path(path, count):
    """Selecciono puntos intermedios repartidos de forma aproximada."""
    n = len(path) - 1
    if n <= count:
        return path[1:-1]
    idx = {
        min(max(1, int(round(i * n / (count + 1)))), n - 1)
        for i in range(1, count + 1)
    }
    return [path[i] for i in sorted(idx)]


def build_route_with_tsp(graph, pts):
    """Concateno tramos de camino minimo entre puntos ordenados del TSP."""
    full_route = []
    for u, v in zip(pts[:-1], pts[1:]):
        try:
            seg = nx.shortest_path(graph, u, v, weight="weight")
            full_route.extend(seg[1:] if full_route else seg)
        except nx.NetworkXNoPath:
            print(f"No path between {u} and {v}, skipping segment")
    return full_route


def smooth_route(route, num_points=500, smoothing=2.0):
    """Suavizo la ruta con splines y conservo los extremos originales."""
    try:
        from scipy.interpolate import splev, splprep
    except ImportError:
        print("SciPy no disponible; se omite el suavizado de la ruta")
        return route

    if len(route) < 4:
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


def _save_raster_fig(
    arr,
    title,
    path,
    cmap,
    transform,
    crs,
    ny_cells,
    show_colorbar=False,
    colorbar_label="Elevacion (m)",
):
    """Guardo en disco una vista previa del raster."""
    fig, ax = plt.subplots(figsize=(6, 4))
    h, w = arr.shape
    extent = grid_extent_latlon(transform, crs, w, h)
    im = ax.imshow(
        arr,
        origin="lower",
        cmap=cmap,
        extent=extent,
    )
    ax.set_xlabel("Longitud (°)")
    ax.set_ylabel("Latitud (°)")
    ax.set_title(title)
    if show_colorbar:
        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label(colorbar_label)
        cbar.ax.set_title(
            f"min={np.nanmin(arr):.1f}\nmax={np.nanmax(arr):.1f}",
            fontsize=8,
            pad=8,
        )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def add_wind_overlay(ax, nx_cells, ny_cells, step=3, transform=None, crs=None):
    """Superpongo vectores de viento para visualizar mejor la ruta."""
    xs = np.arange(0, nx_cells, step)
    ys = np.arange(0, ny_cells, step)
    xg, yg = np.meshgrid(xs, ys)

    lon_grid = np.zeros_like(xg, dtype=float)
    lat_grid = np.zeros_like(yg, dtype=float)
    u_lon = np.zeros_like(xg, dtype=float)
    v_lat = np.zeros_like(yg, dtype=float)

    for r in range(yg.shape[0]):
        for c in range(xg.shape[1]):
            x = int(xg[r, c])
            y = int(yg[r, c])
            wv = wind_field(x, y, nx_cells, ny_cells)

            lat0, lon0 = grid_to_latlon(x, y, transform, crs, ny_cells)
            lat1, lon1 = grid_to_latlon(
                x + 0.35 * wv[0],
                y + 0.35 * wv[1],
                transform,
                crs,
                ny_cells,
            )

            lon_grid[r, c] = lon0
            lat_grid[r, c] = lat0
            u_lon[r, c] = lon1 - lon0
            v_lat[r, c] = lat1 - lat0

    ax.quiver(
        lon_grid,
        lat_grid,
        u_lon,
        v_lat,
        color="deepskyblue",
        alpha=0.55,
        scale=1,
        scale_units="xy",
        width=0.003,
        label="Viento espiral",
        zorder=3,
    )
def render_raster_route(
    obstacles_grid,
    elevation_grid,
    full_path,
    smooth_path,
    waypoints,
    start,
    end,
    output_path,
    city_label,
    transform,
    crs,
    nx_cells,
    ny_cells,
):
    """Renderizo y guardo la visualizacion final sobre elevacion y obstaculos."""
    fig2, ax2 = plt.subplots(figsize=(12, 7))
    extent = grid_extent_latlon(transform, crs, nx_cells, ny_cells)
    im = ax2.imshow(
        elevation_grid,
        origin="lower",
        cmap="terrain",
        alpha=0.8,
        extent=extent,
        zorder=1,
    )
    add_wind_overlay(ax2, nx_cells, ny_cells, transform=transform, crs=crs)

    obs_y, obs_x = np.where(obstacles_grid)
    obs_lats, obs_lons = grid_path_to_latlon(
        list(zip(obs_x.tolist(), obs_y.tolist())),
        transform,
        crs,
        ny_cells,
    )
    ax2.scatter(
        obs_lons,
        obs_lats,
        c="black",
        s=18,
        marker="s",
        label="Obstaculos",
        zorder=5,
    )

    if full_path:
        full_lats, full_lons = grid_path_to_latlon(full_path, transform, crs, ny_cells)
        ax2.plot(
            full_lons,
            full_lats,
            c="orange",
            lw=1.2,
            alpha=0.6,
            label="Ruta grid",
            zorder=6,
        )
        ax2.scatter(
            full_lons,
            full_lats,
            c="orange",
            s=8,
            alpha=0.35,
            label="Puntos de ruta",
            zorder=6,
        )

    if smooth_path:
        smooth_lats, smooth_lons = grid_path_to_latlon(
            smooth_path,
            transform,
            crs,
            ny_cells,
        )
        ax2.plot(
            smooth_lons,
            smooth_lats,
            c="red",
            lw=2.5,
            label="Ruta suavizada",
            zorder=7,
        )

    if waypoints:
        way_lats, way_lons = grid_path_to_latlon(waypoints, transform, crs, ny_cells)
        ax2.scatter(
            way_lons,
            way_lats,
            c="blue",
            s=50,
            marker="o",
            label=f"{len(waypoints)} puntos intermedios",
            zorder=8,
        )

    start_lat, start_lon = grid_to_latlon(start[0], start[1], transform, crs, ny_cells)
    end_lat, end_lon = grid_to_latlon(end[0], end[1], transform, crs, ny_cells)
    ax2.scatter(
        [start_lon],
        [start_lat],
        c="green",
        s=140,
        marker="*",
        label="Inicio",
        zorder=9,
    )
    ax2.scatter(
        [end_lon],
        [end_lat],
        c="magenta",
        s=140,
        marker="X",
        label="Fin",
        zorder=9,
    )

    ax2.set_title(f"Ruta optimizada - {city_label}")
    ax2.set_xlabel("Longitud (°)")
    ax2.set_ylabel("Latitud (°)")

    cbar = fig2.colorbar(im, ax=ax2, pad=0.02)
    cbar.set_label("Elevacion (m)")
    cbar.ax.set_title(
        f"min={np.nanmin(elevation_grid):.1f}\nmax={np.nanmax(elevation_grid):.1f}",
        fontsize=8,
        pad=8,
    )

    legend_handles = [
        Patch(facecolor="black", edgecolor="black", label="Obstaculos"),
        Line2D([0], [0], color="orange", lw=1.2, label="Ruta grid"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="orange",
            lw=0,
            markersize=5,
            alpha=0.6,
            label="Puntos de ruta",
        ),
        Line2D([0], [0], color="red", lw=2.5, label="Ruta suavizada"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="blue",
            lw=0,
            markersize=7,
            label="Puntos intermedios",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="green",
            lw=0,
            markersize=10,
            label="Inicio",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="magenta",
            lw=0,
            markersize=8,
            label="Fin",
        ),
        Line2D(
            [0],
            [0],
            color="deepskyblue",
            lw=2,
            label="Viento espiral",
        ),
    ]
    ax2.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        borderaxespad=0.0,
        framealpha=0.95,
    )

    plt.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
    fig2.savefig(output_path, dpi=150)
    plt.close(fig2)


def execute_raster_route(
    cfg,
    outputs,
    save_animations,
    nx_cells,
    ny_cells,
    connectivity,
    show_plots,
):
    """Ejecuto todo el flujo de ruteo raster para una ciudad."""
    if rasterio is None:
        print("Rasterio no esta disponible; se omite la ruta basada en archivos raster")
        return

    obs_file = require_file(cfg["obstacle_raster"], "raster de obstaculos")
    elev_file = require_file(cfg["elevation_raster"], "raster de elevacion")
    with rasterio.open(elev_file) as ds_elev:
        elev_fallback_crs = ds_elev.crs

    elev_arr, elev_transform, elev_crs = load_raster_as_grid(
        elev_file,
        nx_cells,
        ny_cells,
    )
    elev_arr = np.flipud(elev_arr)
    obs_arr, _, _ = load_raster_as_grid(
        obs_file,
        nx_cells,
        ny_cells,
        fallback_crs=elev_fallback_crs,
    )
    obs_arr = np.flipud(obs_arr)

    obstacles_grid = (obs_arr > POP_THRESHOLD).astype(np.uint8)
    print(
        "Obstaculos: "
        f"{np.sum(obstacles_grid)} celdas | "
        f"Elevacion: {np.min(elev_arr):.0f}-{np.max(elev_arr):.0f} m"
    )

    _save_raster_fig(
        obstacles_grid,
        f"Raster Obstaculos - {cfg['label']}",
        outputs["obstacle_preview"],
        "gray",
        elev_transform,
        elev_crs,
        ny_cells,
        show_colorbar=False,
    )
    _save_raster_fig(
        elev_arr,
        f"Raster Elevacion - {cfg['label']}",
        outputs["elevation_preview"],
        "terrain",
        elev_transform,
        elev_crs,
        ny_cells,
        show_colorbar=True,
        colorbar_label="Elevacion (m)",
    )

    start = raster_latlon_to_grid(
        *cfg["start_latlon"],
        elev_transform,
        elev_crs,
        ny_cells,
    )
    end = raster_latlon_to_grid(*cfg["end_latlon"], elev_transform, elev_crs, ny_cells)
    print(f"Inicio obligatorio (lat,lon): {cfg['start_latlon']} -> celda {start}")
    print(f"Fin obligatorio (lat,lon): {cfg['end_latlon']} -> celda {end}")

    if any(not (0 <= p[0] < nx_cells and 0 <= p[1] < ny_cells) for p in (start, end)):
        raise ValueError("Inicio o fin fuera de la grilla")

    if obstacles_grid[start[1], start[0]] or obstacles_grid[end[1], end[0]]:
        print(
            "Inicio/Fin obligatorios detectados sobre obstaculo; "
            "se habilitan esas dos celdas para mantener tus puntos fijos"
        )
    for x, y in (start, end):
        obstacles_grid[y, x] = 0

    g_raster = build_raster_graph(obstacles_grid, elev_arr, connectivity)
    start_used, end_used, adjusted = reconcile_start_end_to_connected_component(
        g_raster,
        start,
        end,
    )
    if adjusted:
        print(
            f"Ajuste por conectividad: inicio {start} -> {start_used} | "
            f"fin {end} -> {end_used}"
        )

    try:
        path = nx.shortest_path(g_raster, start_used, end_used, weight="weight")
    except nx.NetworkXNoPath as e:
        raise ValueError(
            "No existe camino entre inicio y fin ni tras el ajuste de "
            f"conectividad: {start_used} -> {end_used}"
        ) from e

    inter = select_waypoints_along_path(path, cfg["waypoint_count"])
    full_route = build_route_with_tsp(g_raster, [start_used] + inter + [end_used])

    heights = [float(elev_arr[y, x]) for x, y in full_route]
    route_len = sum(
        np.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(full_route, full_route[1:])
    )
    climb = sum(max(0.0, b - a) for a, b in zip(heights, heights[1:]))
    main_cost = nx.shortest_path_length(g_raster, start_used, end_used, weight="weight")

    print(f"\n--- RUTA OPTIMIZADA RASTER ---\nInicio: {start_used} | Fin: {end_used}")
    print(f"Puntos intermedios objetivo ({cfg['waypoint_count']}): {inter}")
    print(f"Longitud: {route_len:.2f} | Coste: {main_cost:.2f}")
    print(f"Elevacion media: {np.mean(heights):.1f} m | Ascenso: {climb:.1f} m")

    smooth = smooth_route(full_route)
    render_raster_route(
        obstacles_grid,
        elev_arr,
        full_route,
        smooth,
        inter,
        start_used,
        end_used,
        outputs["route_png"],
        cfg["label"],
        elev_transform,
        elev_crs,
        nx_cells,
        ny_cells,
    )
    print(f"Ruta guardada en: {outputs['route_png']}")

    anim_path = smooth or full_route
    fig_a, ax_a = plt.subplots(figsize=(12, 7))
    extent = grid_extent_latlon(elev_transform, elev_crs, nx_cells, ny_cells)
    im_a = ax_a.imshow(
        elev_arr,
        origin="lower",
        cmap="terrain",
        alpha=0.8,
        extent=extent,
        zorder=1,
    )
    add_wind_overlay(
        ax_a,
        nx_cells,
        ny_cells,
        transform=elev_transform,
        crs=elev_crs,
    )

    obs_y, obs_x = np.where(obstacles_grid)
    obs_lats, obs_lons = grid_path_to_latlon(
        list(zip(obs_x.tolist(), obs_y.tolist())),
        elev_transform,
        elev_crs,
        ny_cells,
    )
    ax_a.scatter(obs_lons, obs_lats, c="black", s=18, marker="s", zorder=5)

    full_lats, full_lons = grid_path_to_latlon(
        full_route,
        elev_transform,
        elev_crs,
        ny_cells,
    )
    ax_a.plot(
        full_lons,
        full_lats,
        c="orange",
        lw=1.0,
        alpha=0.55,
        label="Ruta grid",
        zorder=6,
    )
    ax_a.scatter(
        full_lons,
        full_lats,
        c="orange",
        s=8,
        alpha=0.35,
        label="Puntos de ruta",
        zorder=6,
    )

    if inter:
        way_lats, way_lons = grid_path_to_latlon(inter, elev_transform, elev_crs, ny_cells)
        ax_a.scatter(
            way_lons,
            way_lats,
            c="blue",
            s=50,
            marker="o",
            label="Puntos intermedios",
            zorder=8,
        )

    start_lat, start_lon = grid_to_latlon(
        start_used[0],
        start_used[1],
        elev_transform,
        elev_crs,
        ny_cells,
    )
    end_lat, end_lon = grid_to_latlon(
        end_used[0],
        end_used[1],
        elev_transform,
        elev_crs,
        ny_cells,
    )
    ax_a.scatter(
        [start_lon],
        [start_lat],
        c="green",
        s=120,
        marker="*",
        label="Inicio",
        zorder=9,
    )
    ax_a.scatter(
        [end_lon],
        [end_lat],
        c="magenta",
        s=120,
        marker="X",
        label="Fin",
        zorder=9,
    )

    smooth_lats, smooth_lons = grid_path_to_latlon(
        anim_path,
        elev_transform,
        elev_crs,
        ny_cells,
    )
    line_a, = ax_a.plot([], [], c="red", lw=2.5, label="Ruta suavizada", zorder=7)
    dot_a, = ax_a.plot(
        [],
        [],
        marker="o",
        color="red",
        lw=0,
        markersize=8,
        label="Dron (frame actual)",
        zorder=10,
    )

    cbar_a = fig_a.colorbar(im_a, ax=ax_a, pad=0.02)
    cbar_a.set_label("Elevacion (m)")
    cbar_a.ax.set_title(
        f"min={np.nanmin(elev_arr):.1f}\nmax={np.nanmax(elev_arr):.1f}",
        fontsize=8,
        pad=8,
    )

    legend_handles_a = [
        Patch(facecolor="black", edgecolor="black", label="Obstaculos"),
        Line2D([0], [0], color="orange", lw=1.0, label="Ruta grid"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="orange",
            lw=0,
            markersize=5,
            alpha=0.6,
            label="Puntos de ruta",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="blue",
            lw=0,
            markersize=7,
            label="Puntos intermedios",
        ),
        Line2D([0], [0], color="red", lw=2.5, label="Ruta suavizada"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="red",
            lw=0,
            markersize=7,
            label="Dron (frame actual)",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="green",
            lw=0,
            markersize=10,
            label="Inicio",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="magenta",
            lw=0,
            markersize=8,
            label="Fin",
        ),
        Line2D(
            [0],
            [0],
            color="deepskyblue",
            lw=2,
            label="Viento espiral",
        ),
    ]
    ax_a.legend(
        handles=legend_handles_a,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        borderaxespad=0.0,
        framealpha=0.95,
    )
    ax_a.set_title(f"Ruta optimizada - {cfg['label']}")
    ax_a.set_xlabel("Longitud (°)")
    ax_a.set_ylabel("Latitud (°)")
    plt.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))

    def init_a():
        line_a.set_data([], [])
        dot_a.set_data([], [])
        return line_a, dot_a

    def upd_a(f):
        idx = min(f, len(anim_path) - 1)
        line_a.set_data(smooth_lons, smooth_lats)
        dot_a.set_data([smooth_lons[idx]], [smooth_lats[idx]])
        return line_a, dot_a

    if save_animations:
        ani_r = FuncAnimation(
            fig_a,
            upd_a,
            frames=len(anim_path),
            init_func=init_a,
            blit=True,
            interval=20,
            repeat=True,
        )
        _save_animation(
            ani_r,
            outputs["raster_animation"],
            "Animacion guardada como",
            "No se pudo guardar la animacion raster",
        )

    if show_plots:
        plt.show()
    plt.close(fig_a)


def run_city(city, show_plots=True, save_animations=True):
    """Lanzo el flujo completo para la ciudad seleccionada."""
    cfg = CITY_CONFIG[city]
    outputs = city_outputs(city)
    print(f"\n=== Ejecutando ciudad: {cfg['label']} ===")
    execute_raster_route(
        cfg,
        outputs,
        save_animations,
        NX_CELLS,
        NY_CELLS,
        CONNECTIVITY,
        show_plots,
    )


def parse_args():
    """Leo y valido los argumentos de linea de comandos."""
    parser = argparse.ArgumentParser(description="Ruta de drones unificada por ciudad")
    parser.add_argument(
        "--city",
        help="Ciudad objetivo: coruna, coruña, santiago o vigo",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="No abrir ventanas de matplotlib",
    )
    parser.add_argument("--no-animations", action="store_true", help="No guardar GIFs")
    return parser.parse_args()


def choose_city_interactively(remaining_cities):
    """Pido por consola una ciudad pendiente de ejecutar."""
    options = list(CITY_CONFIG.keys())
    print("Opciones de ciudad disponibles:")
    for i, c in enumerate(options, start=1):
        status = "" if c in remaining_cities else " (ya ejecutada)"
        print(f"  {i}. {c}{status}")

    while True:
        raw = input("Elige ciudad (nombre o numero): ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            selected = options[int(raw) - 1]
            if selected in remaining_cities:
                return selected
            print("Esa ciudad ya se ha ejecutado. Elige una pendiente.")
            continue

        c = city_key(raw)
        if c in remaining_cities:
            return c
        if c in CITY_CONFIG:
            print("Esa ciudad ya se ha ejecutado. Elige una pendiente.")
            continue

        print(
            "Entrada no valida. Escribe una ciudad pendiente o un numero de la lista."
        )


def main():
    """Inicio el programa y decido la ciudad objetivo."""
    args = parse_args()
    show_plots = not args.no_show
    save_animations = SAVE_ANIMATIONS and not args.no_animations

    if args.city:
        city = city_key(args.city)
        if city not in CITY_CONFIG:
            valid = ", ".join(sorted(CITY_CONFIG.keys()) + ["coruña"])
            raise ValueError(f"Ciudad no valida: {args.city}. Usa: {valid}")
        run_city(
            city=city,
            show_plots=show_plots,
            save_animations=save_animations,
        )
        return

    pending_cities = list(CITY_CONFIG.keys())
    while pending_cities:
        city = choose_city_interactively(pending_cities)
        run_city(
            city=city,
            show_plots=show_plots,
            save_animations=save_animations,
        )
        pending_cities.remove(city)

    print("\nYa se han ejecutado las tres ciudades. Fin de la sesion interactiva.")


if __name__ == "__main__":
    main()
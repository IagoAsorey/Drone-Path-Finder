from pathlib import Path

# --- RUTAS DE CARPETAS ---
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "resultados"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True) # Crea la carpeta si no existe

def resource_path(filename):
    return BASE_DIR / filename

# --- PARÁMETROS GLOBALES ---
NX_CELLS = 45
NY_CELLS = 30
CONNECTIVITY = 4
POP_THRESHOLD = 20
ELEV_PENALTY = 0.005
CLIMB_PENALTY = 0.5
SAVE_ANIMATIONS = True

# --- CONFIGURACIÓN DE CIUDADES ---
CITY_CONFIG = {
    "coruna": {
        "label": "Coruña",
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
    }
}
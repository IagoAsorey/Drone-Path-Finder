"""
Configuración global para el proyecto de rutas de drones.
"""

from pathlib import Path


# Rutas y configuraciones de archivos
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "resultados"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True) # Crea la carpeta si no existe

def resource_path(filename):
    return BASE_DIR / filename

# Parametros globales
CONNECTIVITY = 8        # 4 para movimientos ortogonales, 8 para incluir diagonales
NX_CELLS = 45           # Número de celdas en el eje X (ancho)
NY_CELLS = 35           # Número de celdas en el eje Y (alto)

CLIMB_PENALTY = 2.0     # Penalización por cada metro de ascenso
ELEV_PENALTY = 0.01     # Penalización por cada metro de elevación/ por volar muy alto
POP_THRESHOLD = 10      # Umbral de población para considerar una celda como obstáculo

WIND_FORCE = 2.0        # Constante de fuerza del viento
WIND_TYPE = "circular"  # Tipo de viento: "circular" o "uniforme"
WIND_SPIN_DIR = -1       # Viento circular: 1 para giro Antihorario, -1 para giro Horario
WIND_VECTOR = (1, 0)    # Viento uniforme: dirección (X,Y). Ej: (1,0) es viento hacia el este

EMERGY_LANDING_MAX_DIST = 3     # Distancia máxima en celdas para buscar zonas de aterrizaje de emergencia
EMERGY_LANDING_MAX_SLOPE = 30   # Pendiente máxima en grados para considerar
EMERGY_LANDING_MAX_POP = 5      # Población máxima permitida en la zona de aterrizaje de emergencia

SAVE_ANIMATIONS = False  # Guardar animaciones 

# Configuración de ciudades 
CITY_CONFIG = {
    "coruña": {
        "label": "Coruña",
        "obstacle_raster": resource_path("poblaciones/poblacion-coruña.tif"),
        "elevation_raster": resource_path("elevaciones/elevacion-coruña.tif"),
        "start_latlon": (43.3044, -8.3775904),
        "end_latlon": (43.3446688, -8.3889104),
        "waypoint_count": 5,
        "no_fly_zones": [((43.28888077, -8.3884241681), (43.313310330, -8.3675190105))],
    },
    "santiago": {
        "label": "Santiago",
        "obstacle_raster": resource_path("poblaciones/poblacion-santiago.tif"),
        "elevation_raster": resource_path("elevaciones/elevacion-santiago.tif"),
        "start_latlon": (42.89285, -8.42089),
        "end_latlon": (42.86841, -8.56752),
        "waypoint_count": 15,
        "no_fly_zones": [((42.8746326302, -8.4079431807), (42.9172661048, -8.4228254408))],
    },
    "vigo": {
        "label": "Vigo",
        "obstacle_raster": resource_path("poblaciones/poblacion-vigo.tif"),
        "elevation_raster": resource_path("elevaciones/elevacion-vigo.tif"),
        "start_latlon": (42.22216, -8.63212),
        "end_latlon": (42.1879648, -8.7139768),
        "waypoint_count": 10,
        "no_fly_zones": [((42.217168122, -8.6306216818), (42.247138739, -8.622913274))],
    }
}
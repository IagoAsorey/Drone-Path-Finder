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
NY_CELLS = 30           # Número de celdas en el eje Y (alto)

CLIMB_PENALTY = 0.5     # Penalización por cada metro de ascenso
ELEV_PENALTY = 0.005    # Penalización por cada metro de elevación
POP_THRESHOLD = 15      # Umbral de población para considerar una celda como obstáculo

WIND_FORCE = 2.0        # Constante de fuerza del viento
WIND_TYPE = "uniforme"  # Tipo de viento: "circular" o "uniforme"
WIND_SPIN_DIR = 1       # Viento circular: 1 para giro Antihorario, -1 para giro Horario
WIND_VECTOR = (-1, -1)  # Viento uniforme: dirección (X,Y). Ej: (1,0) es viento hacia el este

SAVE_ANIMATIONS = True  # Guardar animaciones 

# Configuración de ciudades 
CITY_CONFIG = {
    "coruña": {
        "label": "Coruña",
        "obstacle_raster": resource_path("poblaciones/poblacion-coruña.tif"),
        "elevation_raster": resource_path("elevaciones/elevacion-coruña.tif"),
        "start_latlon": (43.3044, -8.3775904),
        "end_latlon": (43.3446688, -8.3889104),
        "waypoint_count": 6,
        "no_fly_zones": [((43.2888807785632, -8.388424168183997), (43.31331033079276, -8.367519010558981))],
    },
    "santiago": {
        "label": "Santiago",
        "obstacle_raster": resource_path("poblaciones/poblacion-santiago.tif"),
        "elevation_raster": resource_path("elevaciones/elevacion-santiago.tif"),
        "start_latlon": (42.89285, -8.42089),
        "end_latlon": (42.86841, -8.56752),
        "waypoint_count": 14,
        "no_fly_zones": [((42.874632630240136, -8.407943180760718), (42.917266104879914, -8.422825440885667))],
    },
    "vigo": {
        "label": "Vigo",
        "obstacle_raster": resource_path("poblaciones/poblacion-vigo.tif"),
        "elevation_raster": resource_path("elevaciones/elevacion-vigo.tif"),
        "start_latlon": (42.22216, -8.63212),
        "end_latlon": (42.1879648, -8.7139768),
        "waypoint_count": 9,
        "no_fly_zones": [((42.217168122, -8.6306216818), (42.247138739, -8.622913274))],
    }
}
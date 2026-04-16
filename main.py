from pathlib import Path
from funciones import ejecutar_simulacion_ciudad

# La carpeta donde está este script
BASE_DIR = Path(__file__).resolve().parent

# Aquí pones TODAS las variables para configurar cada ciudad y que la matemática aplique correctamente
ciudades_config = {
    "Santiago": {
        "grid_size": (45, 30),
        "connectivity": 4,
        "start": (42.89285, -8.42089),
        "end": (42.86841, -8.56752),
        "waypoints": 14,
        "pop_threshold": 20,
        "elev_penalty": 0.005,
        "climb_penalty": 0.5,
        "pop_raster": str(BASE_DIR / "datos" / "poblacion santiago.tif"),
        "elev_raster": str(BASE_DIR / "datos" / "elevacion santiago.tif"),
        "out_gif": str(BASE_DIR / "gifs" / "ruta_santiago.gif"),
    },
    "Vigo": {
        "grid_size": (45, 30),
        "connectivity": 4,
        "start": (42.22216, -8.63212),
        "end": (42.1879648, -8.7139768),
        "waypoints": 9,
        "pop_threshold": 20,
        "elev_penalty": 0.005,
        "climb_penalty": 0.5,
        "pop_raster": str(BASE_DIR / "datos" / "poblacion vigo.tif"),
        "elev_raster": str(BASE_DIR / "datos" / "elevacion vigo.tif"),
        "out_gif": str(BASE_DIR / "gifs" / "ruta_vigo.gif"),
    },
    "Coruña": {
        "grid_size": (45, 30),
        "connectivity": 4,
        "start": (43.3044, -8.3775904),
        "end": (43.3446688, -8.3889104),
        "waypoints": 6,
        "pop_threshold": 20,
        "elev_penalty": 0.005,
        "climb_penalty": 0.5,
        "pop_raster": str(BASE_DIR / "datos" / "poblacion coruña.tif"),
        "elev_raster": str(BASE_DIR / "datos" / "elevacion coruña.tif"),
        "out_gif": str(BASE_DIR / "gifs" / "ruta_coruna.gif"),
    }
}

if __name__ == "__main__":
    for nombre_ciudad, configuracion in ciudades_config.items():
        # Llama al motor de procesamiento real para cada ciudad
        ejecutar_simulacion_ciudad(nombre_ciudad, configuracion)
        
    print("¡Proceso finalizado! Los GIFs se han generado en la carpeta respectiva.")
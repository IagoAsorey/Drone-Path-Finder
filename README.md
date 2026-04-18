# Simulador de Rutas de Drones

Este proyecto es un simulador geoespacial que calcula y optimiza trayectorias de vuelo para drones. Utiliza mapas de elevación y densidad de población (en formato `.tif`) para trazar rutas seguras que evitan zonas altamente pobladas, minimizan el ascenso por montañas abruptas y tienen en cuenta la resistencia del viento.

## Características Principales
* **Búsqueda Óptima de Rutas:** Utiliza algoritmos de grafos (`NetworkX`) para encontrar el camino más eficiente.
* **Procesamiento Geoespacial:** Lee, reproyecta y procesa mapas satelitales/TIF mediante `Rasterio`.
* **Suavizado de Trayectorias:** Aplica *Splines* (`SciPy`) para transformar movimientos robóticos en curvas de vuelo fluidas y realistas.
* **Generación de Reportes:** Exporta automáticamente el mapa estático de la ruta (`.png`) y una animación del vuelo (`.gif`) en la carpeta `resultados/`.

---

## Requisitos Previos e Instalación

Para ejecutar este proyecto en un equipo nuevo, necesitas tener instalado **Python 3.8 o superior**. Se recomienda encarecidamente utilizar un entorno virtual para evitar conflictos con otras librerías de tu sistema.

### Paso 1: Clonar/Descargar el proyecto
Asegúrate de que tienes todos los archivos del proyecto (`main.py`, `funciones.py`, `config.py`) en una misma carpeta.

### Paso 2: Crear la estructura de carpetas de los mapas
Como estás en un ordenador nuevo, es muy probable que no tengas los mapas `.tif`. Crea las siguientes carpetas en la raíz del proyecto y mete dentro los mapas correspondientes según se definen en `config.py`:
* `poblaciones/` (ej. `poblacion-coruña.tif`, `poblacion-vigo.tif`, etc.)
* `elevaciones/` (ej. `elevacion-coruña.tif`, `elevacion-vigo.tif`, etc.)

### Paso 3: Crear y activar un entorno virtual (Recomendado)
Abre tu terminal o línea de comandos en la carpeta del proyecto y ejecuta:

**En Windows:**
```bash
python -m venv venv
venv\Scripts\activate
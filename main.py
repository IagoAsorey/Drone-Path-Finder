"""
Módulo principal del simulador de rutas de drones.
Gestiona la interfaz interactiva por consola y el flujo de ejecución.
"""

from config import CITY_CONFIG
from funciones import process_city


def choose_city_interactively(remaining_cities):
    """Muestra un menú interactivo y captura la selección del usuario."""
    print("\n  0) Salir")

    # Mostramos las opciones enumeradas basadas en la configuración
    for i, c in enumerate(remaining_cities):
        label = CITY_CONFIG[c]["label"]
        print(f"  {i+1}) {label}")

    print("  T) Todas:")

    while True:
        raw = input("\nElige una ciudad (numero o nombre), 'T' para todas o '0' para salir: ").strip().lower()

        # Comprobamos señales del sistema (Salir o Todas)
        if raw in ["0", "salir", "exit"]:
            return "EXIT_SIGNAL"
        if raw in ['t', 'todas', 'all']:
            return "ALL_CITIES"
        
        # Comprobamos si el usuario introdujo un número válido
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(remaining_cities):
                return remaining_cities[idx]
        
        # Comprobamos si el usuario escribió el nombre de la ciudad
        for c in remaining_cities:
            if c == raw or CITY_CONFIG[c]["label"].lower() == raw:
                return c
                
        print("Entrada no válida. Escribe una ciudad pendiente o su número.")

def main():
    """Función principal que inicializa el bucle del programa."""
    pending_cities = list(CITY_CONFIG.keys())
    
    print("========================================")
    print("   SIMULADOR DE RUTAS DE DRONES      ")
    print("========================================")

    # Bucle principal que se ejecuta mientras queden ciudades
    while pending_cities:
        city_id = choose_city_interactively(pending_cities)
        
        # Finaliza la ejecución del programa si el usuario decide salir
        if city_id == "EXIT_SIGNAL":
            print("\nSaliendo del programa.")
            return

        # Procesa todas las ciudades restantes
        if city_id == "ALL_CITIES":
            print("\nProcesando todas las ciudades restantes...")
            for c in pending_cities:
                process_city(c, CITY_CONFIG[c])
            pending_cities.clear()
            continue

        # Si eligió solo una ciudad, la procesamos y la quitamos de la lista
        process_city(city_id, CITY_CONFIG[city_id])
        pending_cities.remove(city_id)

    print("\nTodas las ciudades han sido procesadas con éxito. Revisa la carpeta 'resultados/'.")

if __name__ == "__main__":
    main()
import argparse
from config import CITY_CONFIG
from funciones import procesar_ciudad

def choose_city_interactively(remaining_cities):
    print("\nCiudades pendientes de procesar:")
    for i, c in enumerate(remaining_cities):
        label = CITY_CONFIG[c]["label"]
        print(f"  {i+1}) {label}")

    while True:
        raw = input("\nElige una ciudad (numero o nombre): ").strip().lower()
        
        # Lógica para seleccionar por número
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(remaining_cities):
                return remaining_cities[idx]
        
        # Lógica para seleccionar por nombre
        for c in remaining_cities:
            if c == raw or CITY_CONFIG[c]["label"].lower() == raw:
                return c
                
        print("Entrada no válida. Escribe una ciudad pendiente o su número.")

def main():
    pending_cities = list(CITY_CONFIG.keys())
    
    print("========================================")
    print("   SIMULADOR DE RUTAS DE DRONES 🚀      ")
    print("========================================")

    while pending_cities:
        city_key = choose_city_interactively(pending_cities)
        
        # Llamamos al motor que está en funciones.py y le pasamos su config
        procesar_ciudad(city_key, CITY_CONFIG[city_key])
        
        # La quitamos de la lista para no repetirla
        pending_cities.remove(city_key)

    print("\n¡Todas las ciudades han sido procesadas con éxito! Revisa la carpeta 'resultados/'.")

if __name__ == "__main__":
    main()
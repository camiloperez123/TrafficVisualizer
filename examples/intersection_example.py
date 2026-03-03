#!/usr/bin/env python3
"""
Ejemplo de uso del Editor de Intersecciones de Caminos

Este script demuestra cómo:
1. Crear una intersección con vértices personalizados
2. Agregar vías (entradas/salidas)
3. Simular detección de cruces
4. Obtener estadísticas
"""

import sys
from pathlib import Path
import cv2
import numpy as np

# Agregar ruta del proyecto
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR))

from src.core.road_intersection import RoadIntersection
from src.core.intersection_editor import IntersectionEditor


def example_1_create_intersection():
    """Ejemplo 1: Crear una intersección de 4 vías (cruce en X)"""
    print("\n" + "="*60)
    print("EJEMPLO 1: Crear una intersección simple de 4 vías")
    print("="*60)
    
    # Crear intersección
    intersection = RoadIntersection("Plaza Centro", color=(0, 255, 255))
    
    # Definir vértices (perspectiva de vista desde arriba)
    vertices = [
        (150, 150),   # arriba-izquierda
        (450, 130),   # arriba-derecha
        (480, 370),   # abajo-derecha
        (120, 380)    # abajo-izquierda
    ]
    intersection.set_vertices(vertices)
    
    print(f"✓ Intersección '{intersection.name}' creada con {len(vertices)} vértices")
    
    # Agregar vías (calles de entrada y salida)
    roads = [
        ("Norte", "entrada", (300, 50), (300, 150)),
        ("Sur", "salida", (300, 380), (300, 480)),
        ("Este", "entrada", (480, 250), (600, 250)),
        ("Oeste", "salida", (50, 250), (120, 250))
    ]
    
    for name, road_type, start, end in roads:
        intersection.add_road(name, road_type, start, end)
        print(f"  ✓ Vía '{name}' ({road_type}): {start} → {end}")
    
    # Obtener estadísticas
    stats = intersection.get_statistics()
    print(f"\n📊 Estadísticas:")
    print(f"  - Vértices: {stats['total_vertices']}")
    print(f"  - Vías totales: {stats['total_roads']}")
    print(f"  - Entradas: {stats['entrada_roads']}")
    print(f"  - Salidas: {stats['salida_roads']}")
    
    return intersection


def example_2_simulate_vehicle_crossing(intersection):
    """Ejemplo 2: Simular cruces de vehículos"""
    print("\n" + "="*60)
    print("EJEMPLO 2: Simular detección de cruces de vehículos")
    print("="*60)
    
    # Simular movimientos de vehículos
    vehicles = [
        {
            "id": 1,
            "path": [(300, 100), (300, 150), (300, 200), (300, 250), (300, 300), (300, 350)],
            "name": "Auto 1 (Sur)"
        },
        {
            "id": 2,
            "path": [(100, 250), (150, 250), (200, 250), (300, 250), (400, 250), (550, 250)],
            "name": "Auto 2 (Este)"
        },
        {
            "id": 3,
            "path": [(350, 100), (340, 150), (330, 200), (320, 250), (310, 300), (300, 350)],
            "name": "Auto 3 (SO)"
        }
    ]
    
    print(f"\nSimulando {len(vehicles)} vehículos...")
    
    for vehicle in vehicles:
        print(f"\n{vehicle['name']}:")
        path = vehicle['path']
        
        for i in range(1, len(path)):
            prev_pos = path[i-1]
            curr_pos = path[i]
            
            # Verificar si cruzó alguna vía
            road_crossed = intersection.check_crossing(vehicle['id'], prev_pos, curr_pos, frame_idx=i)
            
            if road_crossed:
                print(f"  ✓ Frame {i}: Cruzó vía '{road_crossed}' en {curr_pos}")
    
    # Mostrar historial de cruces
    print(f"\n📋 Historial de cruces ({len(intersection.crossing_history)} eventos):")
    for crossing in intersection.crossing_history:
        print(f"  - Vehículo {crossing['track_id']}: {crossing['road_name']} @ Frame {crossing['frame']}")
    
    return intersection


def example_3_draw_intersection():
    """Ejemplo 3: Dibujar la intersección en un frame"""
    print("\n" + "="*60)
    print("EJEMPLO 3: Visualizar la intersección")
    print("="*60)
    
    # Crear frame vacío
    frame = np.zeros((600, 700, 3), dtype=np.uint8)
    frame[:] = (50, 50, 50)  # Fondo gris oscuro
    
    # Crear intersección del ejemplo 1
    intersection = example_1_create_intersection()
    
    # Dibujar intersección con vértices editables
    display = intersection.draw(frame, draw_vertices=True)
    
    print("✓ Intersección dibujada con vértices visibles")
    
    # Guardar imagen (si OpenCV está disponible)
    try:
        output_path = ROOT_DIR / "intersection_example.png"
        cv2.imwrite(str(output_path), display)
        print(f"✓ Imagen guardada en: {output_path}")
    except Exception as e:
        print(f"⚠️  No se pudo guardar imagen: {e}")
    
    return display


def example_4_editor_workflow():
    """Ejemplo 4: Flujo de uso del editor interactivo"""
    print("\n" + "="*60)
    print("EJEMPLO 4: Flujo del editor (simulado)")
    print("="*60)
    
    editor = IntersectionEditor()
    
    print("\n1️⃣ Modo creación (vertex):")
    editor.set_mode('vertex')
    
    print("   → Simulando click en (300, 250)...")
    # En la UI real, esto crearía un cuadrado base
    editor.temp_vertices = [
        (250, 200), (350, 200), (350, 300), (250, 300)
    ]
    print(f"   ✓ Cuadrado base creado con {len(editor.temp_vertices)} vértices")
    
    print("\n2️⃣ Completando intersección (click derecho)...")
    from src.core.road_intersection import RoadIntersection
    editor.current_intersection = RoadIntersection("Intersección Ejemplo")
    editor.current_intersection.set_vertices(editor.temp_vertices)
    editor.temp_vertices = []
    editor.set_mode('edit')
    print(f"   ✓ Intersección creada, pasando a modo edición")
    
    print("\n3️⃣ Modo edición (edit):")
    print("   → Drag vertex 0 a (200, 150)...")
    editor.dragging_vertex_idx = 0
    editor.current_intersection.drag_vertex(0, (200, 150))
    editor.dragging_vertex_idx = None
    print(f"   ✓ Vértice 0 movido a (200, 150)")
    
    print("\n4️⃣ Agregar vías:")
    editor.current_intersection.add_road("Entrada N", "entrada", (300, 100), (300, 200))
    editor.current_intersection.add_road("Salida S", "salida", (300, 300), (300, 400))
    stats = editor.current_intersection.get_statistics()
    print(f"   ✓ {stats['total_roads']} vías agregadas")
    
    print("\n5️⃣ Resumen final:")
    print(f"   - Vértices: {stats['total_vertices']}")
    print(f"   - Vías: {stats['total_roads']}")
    print(f"   - Entradas: {stats['entrada_roads']}")
    print(f"   - Salidas: {stats['salida_roads']}")


if __name__ == "__main__":
    print("\n" + "🛣️ " + "EJEMPLOS DE USO - EDITOR DE INTERSECCIONES".center(56) + " 🛣️")
    
    # Ejecutar ejemplos
    intersection = example_1_create_intersection()
    intersection = example_2_simulate_vehicle_crossing(intersection)
    
    try:
        display = example_3_draw_intersection()
    except Exception as e:
        print(f"⚠️  Error en ejemplo 3: {e}")
    
    example_4_editor_workflow()
    
    print("\n" + "="*60)
    print("✅ Ejemplos completados")
    print("="*60)
    print("\nPróximos pasos:")
    print("1. Ejecuta la GUI: python3 src/app.py")
    print("2. Carga un video")
    print("3. Presiona 'I' para activar modo intersecciones")
    print("4. Sigue las instrucciones en pantalla")
    print("\n")

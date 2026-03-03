#!/usr/bin/env python3
"""
Demo - Prueba del nuevo sistema de intersecciones de caminos
Crea una intersección de ejemplo y muestra cómo usarla.
"""

import sys
from pathlib import Path
import cv2
import numpy as np

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.core.road_intersection import RoadIntersection
from src.core.intersection_editor import IntersectionEditor


def demo_road_intersection():
    """Demuestra cómo crear y usar una intersección de caminos."""
    
    print("\n" + "="*60)
    print("DEMO: Sistema de Intersecciones de Caminos")
    print("="*60 + "\n")
    
    # 1. Crear una intersección
    print("1. Creando intersección 'Cruce Centro'...")
    intersection = RoadIntersection("Cruce Centro", color=(255, 255, 0))
    
    # 2. Definir vértices en perspectiva (simulando vista de cámara)
    print("2. Definiendo vértices en perspectiva...")
    vertices = [
        (150, 100),   # arriba-izquierda (más cercano a la cámara)
        (350, 80),    # arriba-derecha
        (450, 350),   # abajo-derecha (lejano)
        (50, 370)     # abajo-izquierda (lejano)
    ]
    intersection.set_vertices(vertices)
    print(f"   ✓ {len(vertices)} vértices establecidos")
    
    # 3. Agregar vías (caminos) de entrada y salida
    print("3. Agregando vías...")
    
    # Vía 1: Calle Principal (entrada, verde)
    intersection.add_road(
        "Calle Principal", 
        "entrada", 
        start=(150, 100),
        end=(50, 370),
        color=(0, 255, 0)
    )
    print("   ✓ 'Calle Principal' (entrada) agregada")
    
    # Vía 2: Avenida Secundaria (salida, rojo)
    intersection.add_road(
        "Avenida Secundaria",
        "salida",
        start=(350, 80),
        end=(450, 350),
        color=(0, 0, 255)
    )
    print("   ✓ 'Avenida Secundaria' (salida) agregada")
    
    # Vía 3: Calle Transversal (entrada, verde)
    intersection.add_road(
        "Calle Transversal",
        "entrada",
        start=(450, 350),
        end=(50, 370),
        color=(0, 255, 0)
    )
    print("   ✓ 'Calle Transversal' (entrada) agregada")
    
    # 4. Mostrar estadísticas
    print("\n4. Estadísticas de la intersección:")
    stats = intersection.get_statistics()
    for key, value in stats.items():
        if key != 'name':
            print(f"   - {key}: {value}")
    
    # 5. Simular detección de cruces
    print("\n5. Simulando cruces de vehículos...")
    
    # Vehículo 1 cruza "Calle Principal"
    prev_pos = (100, 150)
    curr_pos = (75, 250)
    road_crossed = intersection.check_crossing(track_id=1, prev_pos=prev_pos, curr_pos=curr_pos, frame_idx=42)
    if road_crossed:
        print(f"   ✓ Vehículo #1 cruzó: {road_crossed}")
    
    # Vehículo 2 cruza "Avenida Secundaria"
    prev_pos = (320, 100)
    curr_pos = (420, 300)
    road_crossed = intersection.check_crossing(track_id=2, prev_pos=prev_pos, curr_pos=curr_pos, frame_idx=85)
    if road_crossed:
        print(f"   ✓ Vehículo #2 cruzó: {road_crossed}")
    
    # 6. Visualizar la intersección
    print("\n6. Creando visualización...")
    frame = np.zeros((500, 500, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)  # Fondo oscuro
    
    # Dibujar intersección
    display = intersection.draw(frame, draw_vertices=True)
    
    # Guardar imagen
    output_path = ROOT_DIR / 'results' / 'intersection_demo.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), display)
    print(f"   ✓ Imagen guardada en: {output_path}")
    
    # Mostrar
    cv2.imshow("Intersection Demo", display)
    print("\n   Presiona cualquier tecla para cerrar...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # 7. Detalles del historial de cruces
    print("\n7. Historial de cruces:")
    for i, crossing in enumerate(intersection.crossing_history, 1):
        print(f"   {i}. Vehículo #{crossing['track_id']} → {crossing['road_name']} (frame {crossing['frame']})")
    
    print("\n" + "="*60)
    print("✅ DEMO COMPLETADO")
    print("="*60 + "\n")


def demo_intersection_editor():
    """Demuestra el editor interactivo de intersecciones."""
    
    print("\n" + "="*60)
    print("DEMO: Editor Interactivo de Intersecciones")
    print("="*60 + "\n")
    
    print("El editor permite:")
    print("  1. Click izquierdo para agregar vértices")
    print("  2. Click derecho para completar intersección")
    print("  3. Arrastrar vértices para ajustar perspectiva")
    print("  4. Visualización en tiempo real de vías\n")
    
    # Crear editor
    def on_change():
        print("  [Editor] Intersección modificada")
    
    editor = IntersectionEditor(on_change_callback=on_change)
    editor.set_mode('vertex')
    
    # Simular creación de intersección
    print("Simulando creación de intersección...")
    editor.handle_mouse_down((100, 150), button='left')
    editor.handle_mouse_down((300, 120), button='left')
    editor.handle_mouse_down((350, 350), button='left')
    editor.handle_mouse_down((50, 380), button='right')
    
    if editor.current_intersection:
        print(f"✓ Intersección creada: {editor.current_intersection.name}")
        stats = editor.current_intersection.get_statistics()
        print(f"  Vértices: {stats['total_vertices']}")
        print(f"  Vías: {stats['total_roads']}")
    
    print("\n" + "="*60)
    print("✅ DEMO DEL EDITOR COMPLETADO")
    print("="*60 + "\n")


if __name__ == '__main__':
    demo_road_intersection()
    demo_intersection_editor()

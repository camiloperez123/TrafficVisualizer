#!/usr/bin/env python3
"""
Intersection Editor - Editor interactivo para crear intersecciones de caminos con perspectiva
Permite crear polígonos, agregar/quitar vías, y arrastrar vértices para ajustar perspectiva.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List, Callable, Dict
import math


class IntersectionEditor:
    """
    Editor interactivo para crear y modificar intersecciones de caminos.
    Maneja clickeos, arrastres de vértices y creación de vías.
    """
    
    def __init__(self, on_change_callback: Optional[Callable] = None):
        """
        Inicializa el editor.
        
        Args:
            on_change_callback: Función a llamar cuando cambia la intersección
        """
        self.on_change_callback = on_change_callback
        
        # Estado de edición
        self.mode = 'vertex'  # 'vertex' | 'road' | 'edit' | 'none'
        self.temp_vertices = []  # Vértices siendo creados
        self.temp_roads = {}  # {road_name: {'type': 'entrada'|'salida', 'start': pos, 'end': None}}
        self.dragging_vertex_idx = None
        self.hover_vertex_idx = None
        self.vertex_drag_offset = (0, 0)  # Offset del drag
        
        # Última intersección creada (referencia)
        self.current_intersection = None
        
        # Modo inicial: cuadrado de 4 vértices
        self.is_creating_initial_quad = True
    
    def set_mode(self, new_mode: str):
        """Cambia el modo de edición: 'vertex' | 'edit' | 'none'"""
        if new_mode not in ('vertex', 'edit', 'none'):
            raise ValueError(f"Modo inválido: {new_mode}")
        self.mode = new_mode
        if new_mode == 'vertex':
            print(f"📐 Modo: Creando intersección (click para cuadrado base, click derecho para terminar)")
        elif new_mode == 'edit':
            print(f"📐 Modo: Editando intersección (arrastra vértices, click para agregar, click derecho para terminar)")
        else:
            print(f"📐 Modo editor: desactivado")
    
    def get_mode(self) -> str:
        """Obtiene el modo de edición actual."""
        return self.mode
    
    def handle_mouse_down(self, pos: Tuple[int, int], button: str = 'left'):
        """Maneja click del mouse."""
        if self.mode == 'edit' and self.current_intersection:
            # En modo edición, detectar vértice para arrastrar
            vertex_idx = self.current_intersection.get_vertex_at(pos, tolerance=12)
            if vertex_idx is not None:
                self.dragging_vertex_idx = vertex_idx
                self.vertex_drag_offset = pos
                print(f"  ► Arrastrando vértice {vertex_idx}")
                return
        
        if self.mode == 'vertex':
            self._handle_vertex_click(pos, button)
    
    def handle_mouse_move(self, pos: Tuple[int, int]):
        """Maneja movimiento del mouse."""
        if self.mode == 'edit' and self.current_intersection:
            # Detectar hover en vértices
            hover_idx = self.current_intersection.get_vertex_at(pos, tolerance=12)
            self.hover_vertex_idx = hover_idx
            
            # Si estamos arrastrando, mover vértice
            if self.dragging_vertex_idx is not None:
                self.current_intersection.drag_vertex(self.dragging_vertex_idx, pos)
                if self.on_change_callback:
                    self.on_change_callback()
        
        elif self.mode == 'vertex':
            # En modo creación, detectar hover
            if len(self.temp_vertices) > 0:
                # Mostrar hover del primer vértice si es para cerrar
                for i, v in enumerate(self.temp_vertices):
                    dist = math.sqrt((pos[0] - v[0])**2 + (pos[1] - v[1])**2)
                    if dist < 15:
                        self.hover_vertex_idx = i
                        return
            self.hover_vertex_idx = None
    
    def handle_mouse_up(self, pos: Tuple[int, int]):
        """Maneja liberación del mouse."""
        self.dragging_vertex_idx = None
    
    def _handle_vertex_click(self, pos: Tuple[int, int], button: str):
        """Click en modo 'vertex'."""
        if button == 'left':
            # Si es la primera intersección, crear cuadrado base
            if self.current_intersection is None and len(self.temp_vertices) == 0:
                # Crear cuadrado de 100x100 centrado en el click
                size = 50
                quad = [
                    (pos[0] - size, pos[1] - size),   # arriba-izquierda
                    (pos[0] + size, pos[1] - size),   # arriba-derecha
                    (pos[0] + size, pos[1] + size),   # abajo-derecha
                    (pos[0] - size, pos[1] + size)    # abajo-izquierda
                ]
                self.temp_vertices = quad
                print(f"✓ Cuadrado base creado en {pos}")
            else:
                # Agregar vértice adicional
                self.temp_vertices.append(pos)
                print(f"  ✓ Vértice {len(self.temp_vertices)}: {pos}")
        
        elif button == 'right':
            # Click derecho: completar intersección si es la primera vez
            if self.current_intersection is None:
                if len(self.temp_vertices) >= 3:
                    from src.core.road_intersection import RoadIntersection
                    self.current_intersection = RoadIntersection(f"Intersección_1")
                    self.current_intersection.set_vertices(self.temp_vertices)
                    self.temp_vertices = []
                    self.mode = 'edit'  # Cambiar a modo edición para mover vértices
                    print(f"✅ Intersección creada con {len(self.current_intersection.vertices)} vértices")
                    print(f"📍 Ahora puedes arrastrar vértices o agregar más")
                    if self.on_change_callback:
                        self.on_change_callback()
                else:
                    print(f"⚠️  Se necesitan mínimo 3 vértices (tienes {len(self.temp_vertices)})")
            else:
                # En modo edición, completar agregación de vértices
                if len(self.temp_vertices) > 0:
                    # Ya se agregaron vértices, completar
                    for v in self.temp_vertices:
                        self.current_intersection.vertices.append(v)
                    self.temp_vertices = []
                    print(f"✅ Vértices agregados. Total: {len(self.current_intersection.vertices)}")
                    if self.on_change_callback:
                        self.on_change_callback()
    
    def _handle_road_click(self, pos: Tuple[int, int], button: str):
        """Click en modo 'road'."""
        if not self.current_intersection:
            print("⚠️  Crea una intersección primero")
            return
        
        # Para simplificar, usamos un flujo: click-start, click-end, tab para siguiente
        # Esto se maneja mejor desde la UI con un diálogo
        pass
    
    def reset_vertices(self):
        """Reinicia vértices temporales."""
        self.temp_vertices = []
        self.temp_roads = {}
        self.dragging_vertex_idx = None
        self.hover_vertex_idx = None
        print("🔄 Editor reiniciado")
    
    def draw_guide(self, frame: np.ndarray) -> np.ndarray:
        """Dibuja guía de construcción (vértices temporales, etc)."""
        display = frame.copy()
        
        # Si estamos en creación
        if self.mode == 'vertex':
            # Dibujar vértices temporales
            for i, vertex in enumerate(self.temp_vertices):
                x, y = int(vertex[0]), int(vertex[1])
                color = (0, 255, 255) if i == self.hover_vertex_idx else (0, 255, 0)
                cv2.circle(display, (x, y), 8, color, -1)
                cv2.circle(display, (x, y), 10, (255, 255, 255), 2)
                cv2.putText(display, str(i), (x + 12, y - 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Conectar vértices en orden
            if len(self.temp_vertices) > 1:
                pts = np.array([(int(x), int(y)) for x, y in self.temp_vertices], dtype=np.int32)
                cv2.polylines(display, [pts], isClosed=True, color=(100, 255, 100), thickness=2)
        
        # Si estamos en edición y hay vértices temporales por agregar
        if self.mode == 'edit' and len(self.temp_vertices) > 0:
            for i, vertex in enumerate(self.temp_vertices):
                x, y = int(vertex[0]), int(vertex[1])
                cv2.circle(display, (x, y), 8, (100, 255, 100), -1)
                cv2.circle(display, (x, y), 10, (255, 255, 200), 2)
        
        return display
    
    def add_vertex_to_current(self, pos: Tuple[float, float]):
        """Agrega un vértice a la intersección actual."""
        if self.current_intersection:
            self.current_intersection.vertices.append(tuple(pos))
            print(f"✓ Vértice agregado. Total: {len(self.current_intersection.vertices)}")
            if self.on_change_callback:
                self.on_change_callback()
    
    def remove_vertex_from_current(self, vertex_idx: int) -> bool:
        """Elimina un vértice de la intersección actual."""
        if self.current_intersection and 0 <= vertex_idx < len(self.current_intersection.vertices):
            if len(self.current_intersection.vertices) > 3:  # Mínimo 3 vértices
                self.current_intersection.vertices.pop(vertex_idx)
                print(f"✓ Vértice {vertex_idx} eliminado. Total: {len(self.current_intersection.vertices)}")
                if self.on_change_callback:
                    self.on_change_callback()
                return True
            else:
                print(f"⚠️  No se puede eliminar: mínimo 3 vértices requeridos")
                return False
        return False


# Ejemplo de uso
if __name__ == '__main__':
    from src.core.road_intersection import RoadIntersection
    
    # Crear una intersección de ejemplo
    intersection = RoadIntersection("Intersección Centro")
    
    # Definir vértices en perspectiva (ejemplo: vista superior de un cruce)
    intersection.set_vertices([
        (100, 100),   # arriba-izquierda
        (300, 80),    # arriba-derecha
        (350, 300),   # abajo-derecha
        (50, 320)     # abajo-izquierda
    ])
    
    # Agregar vías
    intersection.add_road("Calle Principal", "entrada", (100, 100), (50, 320), color=(0, 255, 0))
    intersection.add_road("Calle Secundaria", "salida", (300, 80), (350, 300), color=(0, 0, 255))
    
    # Simular frame
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    
    # Dibujar
    display = intersection.draw(frame, draw_vertices=True)
    
    # Mostrar
    cv2.imshow("Intersection", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

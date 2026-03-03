#!/usr/bin/env python3
"""
Road Intersection Editor - Sistema avanzado de intersecciones de caminos con perspectiva
Permite crear, editar y detectar cruces en intersecciones complejas de múltiples vías.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import math


class RoadIntersection:
    """Representa una intersección de caminos con múltiples vías (entrada/salida)"""
    
    def __init__(self, name: str, color: Tuple[int, int, int] = (0, 255, 255)):
        self.name = name
        self.color = color
        
        # Vértices del polígono de perspectiva (orden: arriba-izq, arriba-der, abajo-der, abajo-izq)
        self.vertices = []  # Lista de (x, y) puntos que definen la intersección
        
        # Definición de caminos (vías de entrada/salida)
        self.roads = []  # Lista de {
                        #   'name': str,
                        #   'type': 'entrada' | 'salida',
                        #   'start': (x1, y1),  # En coordenadas originales
                        #   'end': (x2, y2),
                        #   'edge_index': int,  # Qué arista del polígono representa
                        #   'color': tuple
                        # }
        
        # Historial de cruces
        self.crossing_history = []  # [{'track_id': int, 'road_name': str, 'frame': int, 'timestamp': float}, ...]
        self.crossings = {}  # {track_id: {'road_name': str, 'frame': int}}
        
        # Estado de edición
        self.vertices_dragging = None  # Índice del vértice siendo arrastrado
        self.hover_vertex = None  # Índice del vértice bajo el mouse
        
    def set_vertices(self, vertices: List[Tuple[float, float]]):
        """Establece los vértices del polígono de perspectiva (mínimo 3)."""
        if len(vertices) < 3:
            raise ValueError("Se necesitan mínimo 3 vértices para una intersección")
        self.vertices = [tuple(v) for v in vertices]
    
    def add_road(self, name: str, road_type: str, start: Tuple[float, float], 
                 end: Tuple[float, float], edge_index: int = 0, 
                 color: Tuple[int, int, int] = None) -> Dict:
        """
        Añade una vía (camino) de entrada o salida.
        
        Args:
            name: Nombre de la vía (ej. "Calle Principal")
            road_type: 'entrada' o 'salida'
            start: Punto inicial en coordenadas de pantalla
            end: Punto final en coordenadas de pantalla
            edge_index: Qué arista del polígono usar (0-3 para cuadrilátero)
            color: Color BGR para visualización
        """
        if road_type not in ('entrada', 'salida'):
            raise ValueError("road_type debe ser 'entrada' o 'salida'")
        
        if color is None:
            color = (0, 255, 0) if road_type == 'entrada' else (0, 0, 255)
        
        road = {
            'name': name,
            'type': road_type,
            'start': tuple(start),
            'end': tuple(end),
            'edge_index': edge_index,
            'color': color
        }
        self.roads.append(road)
        return road
    
    def remove_road(self, road_name: str) -> bool:
        """Elimina una vía por nombre. Retorna True si se eliminó."""
        initial_count = len(self.roads)
        self.roads = [r for r in self.roads if r['name'] != road_name]
        return len(self.roads) < initial_count
    
    def get_road_by_name(self, name: str) -> Optional[Dict]:
        """Obtiene una vía por nombre."""
        for road in self.roads:
            if road['name'] == name:
                return road
        return None
    
    def check_crossing(self, track_id: int, prev_pos: Tuple[float, float], 
                      curr_pos: Tuple[float, float], frame_idx: int) -> Optional[str]:
        """
        Verifica si el vehículo cruzó cualquiera de las vías.
        Retorna el nombre de la vía si hubo cruce, None si no.
        """
        if prev_pos is None or curr_pos is None:
            return None
        
        for road in self.roads:
            if self._vehicle_crossed_road(prev_pos, curr_pos, road):
                # Registrar cruce
                timestamp = 0.0  # Será llenado por el caller
                crossing_data = {
                    'track_id': track_id,
                    'road_name': road['name'],
                    'frame': frame_idx,
                    'timestamp': timestamp,
                    'position': curr_pos
                }
                self.crossing_history.append(crossing_data)
                self.crossings[track_id] = {
                    'road_name': road['name'],
                    'frame': frame_idx
                }
                return road['name']
        
        return None
    
    def _vehicle_crossed_road(self, prev_pos: Tuple[float, float], 
                             curr_pos: Tuple[float, float], 
                             road: Dict) -> bool:
        """
        Verifica si el vehículo cruzó una vía específica.
        Usa intersección de segmentos para precisión.
        """
        x1, y1 = float(road['start'][0]), float(road['start'][1])
        x2, y2 = float(road['end'][0]), float(road['end'][1])
        
        x3, y3 = float(prev_pos[0]), float(prev_pos[1])
        x4, y4 = float(curr_pos[0]), float(curr_pos[1])
        
        # Vector de la línea de la vía
        r_x, r_y = x2 - x1, y2 - y1
        s_x, s_y = x4 - x3, y4 - y3
        
        # Determinante
        denom = r_x * s_y - r_y * s_x
        
        eps = 1e-9
        if abs(denom) < eps:
            return False
        
        # Vector from p1 to p3
        px, py = x3 - x1, y3 - y1
        
        # Parámetros de intersección
        numerator_r = px * s_y - py * s_x
        numerator_s = px * r_y - py * r_x
        
        r = numerator_r / denom
        s = numerator_s / denom
        
        # Hay cruce si r in [0,1] y s in [0,1]
        return (-eps <= r <= 1 + eps) and (-eps <= s <= 1 + eps)
    
    def draw(self, frame: np.ndarray, draw_vertices: bool = False) -> np.ndarray:
        """
        Dibuja la intersección en el frame.
        
        Args:
            frame: Frame de OpenCV (BGR)
            draw_vertices: Si True, muestra puntos editables en los vértices
        """
        display = frame.copy()
        
        if len(self.vertices) < 3:
            return display
        
        # Dibujar polígono de perspectiva
        pts = np.array(self.vertices, dtype=np.int32)
        cv2.polylines(display, [pts], isClosed=True, color=self.color, thickness=3)
        
        # Llenar polígono con transparencia
        overlay = display.copy()
        cv2.fillPoly(overlay, [pts], self.color)
        display = cv2.addWeighted(display, 0.85, overlay, 0.15, 0)
        
        # Dibujar vías (caminos)
        for road in self.roads:
            start = tuple(int(x) for x in road['start'])
            end = tuple(int(x) for x in road['end'])
            
            # Línea de la vía
            cv2.line(display, start, end, road['color'], 4)
            
            # Flecha indicadora de dirección
            direction_vec = (end[0] - start[0], end[1] - start[1])
            length = math.sqrt(direction_vec[0]**2 + direction_vec[1]**2)
            if length > 0:
                # Punto medio para la etiqueta
                mid_x = int((start[0] + end[0]) / 2)
                mid_y = int((start[1] + end[1]) / 2)
                
                # Tipo indicador
                type_symbol = "→" if road['type'] == 'entrada' else "←"
                cv2.putText(display, f"{road['name']} {type_symbol}", 
                           (mid_x - 30, mid_y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, road['color'], 2)
        
        # Dibujar vértices editables
        if draw_vertices:
            for i, vertex in enumerate(self.vertices):
                x, y = int(vertex[0]), int(vertex[1])
                
                # Color diferente si se está hovenando
                color = (255, 255, 0) if i == self.hover_vertex else (0, 255, 255)
                radius = 10 if i == self.hover_vertex else 7
                
                cv2.circle(display, (x, y), radius, color, -1)
                cv2.circle(display, (x, y), radius + 2, (255, 255, 255), 2)
                cv2.putText(display, str(i), (x + 10, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return display
    
    def get_vertex_at(self, pos: Tuple[float, float], tolerance: int = 10) -> Optional[int]:
        """Obtiene el índice del vértice más cercano a una posición, si está dentro de tolerancia."""
        for i, vertex in enumerate(self.vertices):
            dist = math.sqrt((pos[0] - vertex[0])**2 + (pos[1] - vertex[1])**2)
            if dist <= tolerance:
                return i
        return None
    
    def drag_vertex(self, vertex_idx: int, new_pos: Tuple[float, float]):
        """Mueve un vértice a una nueva posición."""
        if 0 <= vertex_idx < len(self.vertices):
            self.vertices[vertex_idx] = tuple(new_pos)
    
    def get_statistics(self) -> Dict:
        """Retorna estadísticas de la intersección."""
        return {
            'name': self.name,
            'total_vertices': len(self.vertices),
            'total_roads': len(self.roads),
            'entrada_roads': len([r for r in self.roads if r['type'] == 'entrada']),
            'salida_roads': len([r for r in self.roads if r['type'] == 'salida']),
            'total_crossings': len(self.crossing_history)
        }

#!/usr/bin/env python3
"""
Exportador de datos a Excel y CSV
"""
import pandas as pd
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import threading
import time


# ─────────────────────────────────────────────────────────────
# Utilidades de normalización y clasificación de anotaciones
# ─────────────────────────────────────────────────────────────

# Traducción de categorías de vehículo a español (para la anotación final)
VEHICLE_CATEGORY_ES = {
    'car': 'Automóvil',
    'motorcycle': 'Motocicleta',
    'bus': 'Bus',
    'truck': 'Camión',
    'unknown': 'Desconocido'
}


def translate_category(vehicle_class: str) -> str:
    """Traduce la categoría de vehículo (clase COCO/YOLO) a una etiqueta en español."""
    return VEHICLE_CATEGORY_ES.get(vehicle_class, vehicle_class.capitalize() if vehicle_class else 'Desconocido')


def confidence_level(confidence: float) -> str:
    """
    Clasifica un valor de confianza numérico (0.0-1.0) en un nivel de precisión
    legible: 'Alta', 'Media' o 'Baja'.
    """
    try:
        c = float(confidence)
    except (TypeError, ValueError):
        return 'Desconocida'
    if c >= 0.70:
        return 'Alta'
    if c >= 0.50:
        return 'Media'
    return 'Baja'


def normalize_crossing_entry(entry: Dict) -> Tuple[str, str]:
    """
    Normaliza una entrada de cruce (ya sea de un CheckpointLine o de una vía
    dentro de un RoadIntersection) a una tupla (nombre_lugar, tipo_movimiento).

    - Para checkpoints: entry tiene 'checkpoint' (nombre/calle) y 'direction'
      ('entrada'/'salida', según hacia qué lado cruzó el vehículo la línea).
    - Para intersecciones: entry tiene 'road' (nombre de la calle/vía) y
      opcionalmente 'road_type' ('entrada'/'salida', definido al crear la vía).
    """
    if 'checkpoint' in entry:
        return entry.get('checkpoint', 'Desconocido'), entry.get('direction', '')
    if 'road' in entry:
        return entry.get('road', 'Desconocido'), entry.get('road_type', entry.get('direction', ''))
    return entry.get('intersection', 'Desconocido'), entry.get('direction', '')


def build_vehicle_annotation(vehicle_id, journey: List[Dict], arrival_order: Optional[int] = None,
                              fps: float = 15.0) -> Dict:
    """
    Construye el registro de anotación completo para un vehículo a partir de su
    recorrido (journey) por checkpoints y/o vías de intersección.

    Incluye: categoría, nivel/valor de confianza, orden de llegada, y la calle
    de origen y de destino (primera y última calle/checkpoint cruzados).
    """
    journey_sorted = sorted(journey, key=lambda x: x['frame']) if journey else []

    places = []
    movements = []
    confidences = []
    for entry in journey_sorted:
        place, movement = normalize_crossing_entry(entry)
        places.append(place)
        movements.append(movement)
        confidences.append(float(entry.get('confidence', 0.0)))

    vehicle_class = journey_sorted[0].get('vehicle_class', 'unknown') if journey_sorted else 'unknown'
    categoria = translate_category(vehicle_class)

    calle_origen = places[0] if places else 'Desconocida'
    calle_destino = places[-1] if len(places) > 1 else (places[0] if places else 'Desconocida')
    ruta_completa = ' → '.join(
        f"{p}({m[0].upper()})" if m else p for p, m in zip(places, movements)
    )

    first_frame = journey_sorted[0]['frame'] if journey_sorted else 0
    last_frame = journey_sorted[-1]['frame'] if journey_sorted else 0

    conf_avg = sum(confidences) / len(confidences) if confidences else 0.0
    conf_min = min(confidences) if confidences else 0.0
    conf_max = max(confidences) if confidences else 0.0

    return {
        'Orden_Llegada': arrival_order if arrival_order is not None else '',
        'ID_Vehiculo': vehicle_id,
        'Categoria': categoria,
        'Calle_Origen': calle_origen,
        'Calle_Destino': calle_destino,
        'Ruta_Completa': ruta_completa,
        'Total_Puntos_Cruzados': len(places),
        'Frame_Inicio': first_frame,
        'Frame_Final': last_frame,
        'Tiempo_Inicio_Seg': f"{first_frame / fps:.2f}",
        'Tiempo_Final_Seg': f"{last_frame / fps:.2f}",
        'Duracion_Seg': f"{(last_frame - first_frame) / fps:.2f}",
        'Confianza_Promedio': f"{conf_avg:.3f}",
        'Confianza_Minima': f"{conf_min:.3f}",
        'Confianza_Maxima': f"{conf_max:.3f}",
        'Nivel_Confianza': confidence_level(conf_avg),
    }


def build_crossing_detail_rows(vehicle_id, journey: List[Dict], arrival_order: Optional[int] = None,
                                fps: float = 15.0) -> List[Dict]:
    """
    Construye una fila detallada por CADA cruce/checkpoint/vía que un vehículo
    atravesó, en orden cronológico (columna 'Orden_Paso').
    """
    journey_sorted = sorted(journey, key=lambda x: x['frame']) if journey else []
    rows = []
    for idx, entry in enumerate(journey_sorted, 1):
        place, movement = normalize_crossing_entry(entry)
        conf = float(entry.get('confidence', 0.0))
        vehicle_class = entry.get('vehicle_class', 'unknown')
        pos = entry.get('position', (0.0, 0.0)) or (0.0, 0.0)
        rows.append({
            'Orden_Llegada': arrival_order if arrival_order is not None else '',
            'ID_Vehiculo': vehicle_id,
            'Orden_Paso': idx,
            'Calle_Checkpoint': place,
            'Tipo_Movimiento': movement,
            'Categoria': translate_category(vehicle_class),
            'Confianza': f"{conf:.3f}",
            'Nivel_Confianza': confidence_level(conf),
            'Frame': entry['frame'],
            'Tiempo_Seg': f"{entry['frame'] / fps:.2f}",
            'Posicion_X': f"{pos[0]:.1f}",
            'Posicion_Y': f"{pos[1]:.1f}",
        })
    return rows


class JourneyCSVWriter:
    """
    Escribe en CSV, en tiempo real, un resumen de anotación por vehículo
    (categoría, confianza, orden de llegada, calle de origen/destino, etc.)
    a medida que cada vehículo termina su recorrido. Es liviano (solo agrega
    filas, sin releer el archivo) por lo que no pierde rendimiento con muchos
    vehículos.
    """

    FIELDNAMES = [
        'Orden_Llegada', 'ID_Vehiculo', 'Categoria', 'Calle_Origen', 'Calle_Destino',
        'Ruta_Completa', 'Total_Puntos_Cruzados', 'Frame_Inicio', 'Frame_Final',
        'Tiempo_Inicio_Seg', 'Tiempo_Final_Seg', 'Duracion_Seg',
        'Confianza_Promedio', 'Confianza_Minima', 'Confianza_Maxima', 'Nivel_Confianza'
    ]

    def __init__(self, output_path: str):
        self.output_path = output_path
        self.lock = threading.Lock()
        self.file = None
        self.writer = None

    def open(self) -> bool:
        try:
            self.file = open(self.output_path, 'w', newline='', encoding='utf-8')
            self.writer = csv.DictWriter(self.file, fieldnames=self.FIELDNAMES)
            self.writer.writeheader()
            print(f"📝 CSV de anotaciones iniciado: {self.output_path}")
            return True
        except Exception as e:
            print(f"❌ Error abriendo CSV de anotaciones: {e}")
            return False

    def write_record(self, record: Dict):
        if not self.writer:
            return
        with self.lock:
            try:
                self.writer.writerow(record)
                self.file.flush()
            except Exception as e:
                print(f"⚠️  Error escribiendo anotación al CSV: {e}")

    def close(self):
        with self.lock:
            if self.file:
                try:
                    self.file.flush()
                    self.file.close()
                    print(f"✅ CSV de anotaciones guardado: {self.output_path}")
                except Exception as e:
                    print(f"⚠️  Error cerrando CSV de anotaciones: {e}")


class RealtimeCSVWriter:
    """Escribe datos en CSV en tiempo real durante el procesamiento"""
    
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.lock = threading.Lock()
        self.file = None
        self.writer = None
        self.headers_written = False
        
    def open(self):
        """Abre el archivo CSV para escritura"""
        try:
            self.file = open(self.output_path, 'w', newline='', encoding='utf-8')
            self.writer = csv.DictWriter(self.file, fieldnames=[
                'Frame', 'ID_Vehiculo', 'Clase', 'Confianza', 
                'BBox_X1', 'BBox_Y1', 'BBox_X2', 'BBox_Y2',
                'Centro_X', 'Centro_Y', 'Ancho', 'Alto'
            ])
            self.writer.writeheader()
            self.headers_written = True
            print(f"📝 CSV en tiempo real iniciado: {self.output_path}")
            return True
        except Exception as e:
            print(f"❌ Error abriendo CSV: {e}")
            return False
    
    def write_tracks(self, frame_idx: int, tracks: List[Dict]):
        """Escribe tracks del frame actual al CSV"""
        if not self.writer or not self.headers_written:
            return
        
        with self.lock:
            try:
                for track in tracks:
                    tid = track.get('track_id')
                    bbox = track.get('bbox', [0, 0, 0, 0])
                    conf = track.get('confidence', 0.0)
                    cls = track.get('class', 2)
                    
                    cx = (bbox[0] + bbox[2]) / 2
                    cy = (bbox[1] + bbox[3]) / 2
                    w = bbox[2] - bbox[0]
                    h = bbox[3] - bbox[1]
                    
                    self.writer.writerow({
                        'Frame': frame_idx,
                        'ID_Vehiculo': tid,
                        'Clase': cls,
                        'Confianza': f'{conf:.3f}',
                        'BBox_X1': f'{bbox[0]:.1f}',
                        'BBox_Y1': f'{bbox[1]:.1f}',
                        'BBox_X2': f'{bbox[2]:.1f}',
                        'BBox_Y2': f'{bbox[3]:.1f}',
                        'Centro_X': f'{cx:.1f}',
                        'Centro_Y': f'{cy:.1f}',
                        'Ancho': f'{w:.1f}',
                        'Alto': f'{h:.1f}'
                    })
                # Flush cada 100 frames para no perder datos
                if frame_idx % 100 == 0:
                    self.file.flush()
            except Exception as e:
                print(f"⚠️  Error escribiendo frame {frame_idx}: {e}")
    
    def close(self):
        """Cierra el archivo CSV"""
        with self.lock:
            if self.file:
                try:
                    self.file.flush()
                    self.file.close()
                    print(f"✅ CSV guardado: {self.output_path}")
                except Exception as e:
                    print(f"⚠️  Error cerrando CSV: {e}")


class ExcelExporter:
    """Clase para exportar resultados del análisis a Excel/CSV"""

    @staticmethod
    def export_full_report(vehicle_records: List[Dict], crossing_details: List[Dict],
                            place_stats: List[Dict], output_path: str) -> bool:
        """
        Exporta el reporte de anotación COMPLETO en un único Excel con 3 hojas:

        1. Resumen_Vehiculos: una fila por vehículo con categoría, nivel/valor
           de confianza, orden de llegada, calle de origen y calle de destino.
        2. Detalle_Cruces: una fila por CADA checkpoint/calle cruzado, en orden.
        3. Estadisticas_Por_Calle: conteo de entradas/salidas y confianza
           promedio por cada checkpoint o vía registrada.

        Args:
            vehicle_records: lista de registros generados con build_vehicle_annotation
            crossing_details: lista de filas generadas con build_crossing_detail_rows
            place_stats: lista de estadísticas por checkpoint/calle
            output_path: ruta del archivo .xlsx de salida

        Returns:
            True si la exportación fue exitosa
        """
        try:
            vehicles_df = pd.DataFrame(vehicle_records)
            if len(vehicles_df) > 0 and 'Orden_Llegada' in vehicles_df.columns:
                vehicles_df = vehicles_df.sort_values('Orden_Llegada')

            details_df = pd.DataFrame(crossing_details)
            if len(details_df) > 0 and 'Orden_Llegada' in details_df.columns:
                details_df = details_df.sort_values(['Orden_Llegada', 'Orden_Paso'])

            stats_df = pd.DataFrame(place_stats)

            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                if len(vehicles_df) > 0:
                    vehicles_df.to_excel(writer, sheet_name='Resumen_Vehiculos', index=False)
                if len(details_df) > 0:
                    details_df.to_excel(writer, sheet_name='Detalle_Cruces', index=False)
                if len(stats_df) > 0:
                    stats_df.to_excel(writer, sheet_name='Estadisticas_Por_Calle', index=False)

            print(f"✅ Reporte de anotación exportado a: {output_path}")
            print(f"   - {len(vehicles_df)} vehículos anotados")
            print(f"   - {len(details_df)} cruces detallados")
            print(f"   - {len(stats_df)} calles/checkpoints con estadísticas")
            return True

        except Exception as e:
            print(f"❌ Error exportando reporte de anotación: {e}")
            import traceback
            traceback.print_exc()
            return False

    @staticmethod
    def export_vehicle_journeys(vehicle_journeys: Dict, checkpoints: List, 
                               output_path: str, fps: float = 15.0) -> bool:
        """
        Exporta el historial de recorridos de vehículos a través de checkpoints
        
        Args:
            vehicle_journeys: {track_id: [{'checkpoint': 'CP1', 'direction': 'in', 'frame': 100, 'timestamp': 3.33, 'vehicle_class': 'car'}, ...]}
            checkpoints: Lista de checkpoints
            output_path: Ruta del archivo de salida
            fps: FPS del video para calcular tiempos
            
        Returns:
            True si la exportación fue exitosa
        """
        try:
            # Hoja 1: Recorridos completos por vehículo (RESUMEN)
            journey_rows = []
            
            for track_id, journey in vehicle_journeys.items():
                if not journey:
                    continue
                
                # Ordenar por frame
                journey_sorted = sorted(journey, key=lambda x: x['frame'])
                
                # Construir recorrido como string con dirección
                route = ' → '.join([
                    f"{j['checkpoint']}({j['direction'][0].upper()})" 
                    for j in journey_sorted
                ])
                
                # Historial detallado con nombres de checkpoints
                detailed_history = ' → '.join([
                    f"{j['checkpoint']}" 
                    for j in journey_sorted
                ])
                
                # Calcular tiempos
                first_frame = journey_sorted[0]['frame']
                last_frame = journey_sorted[-1]['frame']
                duration_frames = last_frame - first_frame
                duration_seconds = duration_frames / fps
                
                # Tipo de vehículo (usar el primero registrado)
                vehicle_class = journey_sorted[0].get('vehicle_class', 'unknown')
                
                journey_rows.append({
                    'ID_Vehiculo': track_id,
                    'Tipo_Vehiculo': vehicle_class,
                    'Historial_Checkpoints': detailed_history,
                    'Recorrido_Completo': route,
                    'Total_Checkpoints': len(journey_sorted),
                    'Frame_Inicio': first_frame,
                    'Frame_Final': last_frame,
                    'Tiempo_Inicio_Seg': f"{first_frame/fps:.2f}",
                    'Tiempo_Final_Seg': f"{last_frame/fps:.2f}",
                    'Duracion_Frames': duration_frames,
                    'Duracion_Segundos': f'{duration_seconds:.2f}',
                    'Primer_Checkpoint': journey_sorted[0]['checkpoint'],
                    'Ultimo_Checkpoint': journey_sorted[-1]['checkpoint']
                })
            
            journey_df = pd.DataFrame(journey_rows)
            
            # Hoja 2: Todos los cruces (DETALLADO - Cada paso por cada checkpoint)
            crossing_rows = []
            
            for track_id, journey in vehicle_journeys.items():
                for idx, crossing in enumerate(sorted(journey, key=lambda x: x['frame']), 1):
                    time_seconds = crossing['frame'] / fps
                    
                    crossing_rows.append({
                        'ID_Vehiculo': track_id,
                        'Paso_Numero': idx,
                        'Checkpoint': crossing['checkpoint'],
                        'Direccion': crossing['direction'],
                        'Tipo_Vehiculo': crossing.get('vehicle_class', 'unknown'),
                        'Confianza': f"{crossing.get('confidence', 0.0):.3f}",
                        'Frame': crossing['frame'],
                        'Tiempo_Segundos': f'{time_seconds:.2f}',
                        'Posicion_X': f"{crossing.get('position', (0,0))[0]:.1f}",
                        'Posicion_Y': f"{crossing.get('position', (0,0))[1]:.1f}"
                    })
            
            crossing_df = pd.DataFrame(crossing_rows)
            
            # NUEVA - Hoja 3: Historial de Checkpoints en Orden (ÚNICO PARA CADA VEHÍCULO)
            checkpoint_history_rows = []
            
            for track_id, journey in vehicle_journeys.items():
                if not journey:
                    continue
                
                journey_sorted = sorted(journey, key=lambda x: x['frame'])
                vehicle_class = journey_sorted[0].get('vehicle_class', 'unknown')
                
                # Crear una fila con todos los checkpoints en orden
                checkpoint_names = [j['checkpoint'] for j in journey_sorted]
                checkpoint_sequence = ' → '.join(checkpoint_names)
                
                checkpoint_history_rows.append({
                    'ID_Vehiculo': track_id,
                    'Tipo_Vehiculo': vehicle_class,
                    'Secuencia_Checkpoints': checkpoint_sequence,
                    'Total_Checkpoints_Visitados': len(journey_sorted),
                    'Primer_Checkpoint': checkpoint_names[0] if checkpoint_names else '',
                    'Ultimo_Checkpoint': checkpoint_names[-1] if checkpoint_names else '',
                    'Duracion_Total_Seg': f"{(journey_sorted[-1]['frame'] - journey_sorted[0]['frame']) / fps:.2f}"
                })
            
            checkpoint_history_df = pd.DataFrame(checkpoint_history_rows)
            
            # Hoja 4: Estadísticas por checkpoint
            checkpoint_stats = []
            
            for cp in checkpoints:
                if hasattr(cp, 'crossing_history'):
                    total_crossings = len(cp.crossing_history)
                    entries = sum(1 for c in cp.crossing_history if c['direction'] == 'entrada')
                    exits = sum(1 for c in cp.crossing_history if c['direction'] == 'salida')
                    
                    checkpoint_stats.append({
                        'Checkpoint': cp.name,
                        'Total_Cruces': total_crossings,
                        'Entradas': entries,
                        'Salidas': exits,
                        'Balance': entries - exits,
                        'Vehiculos_Unicos': len(set(c['track_id'] for c in cp.crossing_history))
                    })
            
            stats_df = pd.DataFrame(checkpoint_stats)
            
            # Exportar a Excel con múltiples hojas
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                if len(journey_df) > 0:
                    journey_df.to_excel(writer, sheet_name='Resumen_Vehiculos', index=False)
                if len(crossing_df) > 0:
                    crossing_df.to_excel(writer, sheet_name='Cruces_Detallados', index=False)
                if len(checkpoint_history_df) > 0:
                    checkpoint_history_df.to_excel(writer, sheet_name='Historial_Checkpoints', index=False)
                if len(stats_df) > 0:
                    stats_df.to_excel(writer, sheet_name='Estadisticas_Checkpoints', index=False)
            
            print(f"✅ Historial de recorridos exportado a: {output_path}")
            print(f"   - {len(journey_rows)} vehículos con recorrido completo")
            print(f"   - {len(crossing_rows)} cruces registrados")
            print(f"   - {len(checkpoint_history_rows)} historiales de checkpoints")
            print(f"   - {len(checkpoint_stats)} checkpoints analizados")
            return True
            
        except Exception as e:
            print(f"❌ Error exportando recorridos: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    @staticmethod
    def export_track_history(track_history: Dict, output_path: str, 
                            format: str = 'xlsx') -> bool:
        """
        Exporta el historial de tracks a Excel o CSV
        
        Args:
            track_history: Diccionario con historial de tracks
            output_path: Ruta del archivo de salida
            format: Formato de salida ('xlsx' o 'csv')
            
        Returns:
            True si la exportación fue exitosa
        """
        try:
            rows = []
            
            for tid, info in track_history.items():
                first_frame = info['first_frame']
                last_frame = info['last_frame']
                bboxes = info['bboxes']
                vehicle_class = info.get('class', 0)
                
                # Calcular centroides
                centroids = []
                for frame_num in sorted(bboxes.keys()):
                    x1, y1, x2, y2 = bboxes[frame_num]
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    centroids.append(f"{frame_num}:({cx:.1f},{cy:.1f})")
                
                # Calcular duración
                duration = last_frame - first_frame + 1
                
                rows.append({
                    'ID_Vehiculo': tid,
                    'Clase': vehicle_class,
                    'Frame_Inicio': first_frame,
                    'Frame_Final': last_frame,
                    'Duracion_Frames': duration,
                    'Total_Detecciones': len(bboxes),
                    'Trayectoria': ' | '.join(centroids[:10])  # Primeros 10 puntos
                })
            
            # Crear DataFrame
            df = pd.DataFrame(rows)
            
            if len(df) == 0:
                print("No hay datos para exportar")
                return False
            
            # Ordenar por frame de inicio
            df = df.sort_values(['Frame_Inicio', 'ID_Vehiculo'])
            
            # Exportar según formato
            if format.lower() == 'csv':
                df.to_csv(output_path, index=False, encoding='utf-8')
            else:
                df.to_excel(output_path, index=False, engine='openpyxl')
            
            print(f"Datos exportados exitosamente a: {output_path}")
            return True
            
        except Exception as e:
            print(f"Error exportando datos: {e}")
            return False
    
    @staticmethod
    def export_statistics(statistics: Dict, track_history: Dict, 
                         output_path: str) -> bool:
        """
        Exporta estadísticas resumidas a Excel
        
        Args:
            statistics: Diccionario con estadísticas
            track_history: Historial de tracks
            output_path: Ruta del archivo de salida
            
        Returns:
            True si la exportación fue exitosa
        """
        try:
            # Crear resumen general
            summary_data = {
                'Métrica': [
                    'Total de Vehículos',
                    'Duración Promedio (frames)',
                    'Duración Máxima (frames)',
                    'Duración Mínima (frames)'
                ],
                'Valor': [
                    statistics.get('total_vehicles', 0),
                    f"{statistics.get('avg_duration', 0):.2f}",
                    statistics.get('max_duration', 0),
                    statistics.get('min_duration', 0)
                ]
            }
            
            summary_df = pd.DataFrame(summary_data)
            
            # Crear datos detallados por vehículo
            detail_rows = []
            for tid, info in track_history.items():
                duration = info['last_frame'] - info['first_frame'] + 1
                detail_rows.append({
                    'ID_Vehiculo': tid,
                    'Frame_Inicio': info['first_frame'],
                    'Frame_Final': info['last_frame'],
                    'Duracion': duration,
                    'Detecciones': len(info['bboxes'])
                })
            
            detail_df = pd.DataFrame(detail_rows)
            detail_df = detail_df.sort_values('Frame_Inicio')
            
            # Escribir ambas hojas
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                summary_df.to_excel(writer, sheet_name='Resumen', index=False)
                detail_df.to_excel(writer, sheet_name='Detalle', index=False)
            
            print(f"Estadísticas exportadas a: {output_path}")
            return True
            
        except Exception as e:
            print(f"Error exportando estadísticas: {e}")
            return False

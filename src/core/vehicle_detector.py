#!/usr/bin/env python3
"""
Vehicle Detector - Detector especializado solo para vehículos
Optimizado para car, truck, bus, motorcycle
"""
import os
import sys
from pathlib import Path
import cv2
import numpy as np
from typing import Optional, Dict, List, Tuple

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

from src.trackers.tracker_bytetrack import ByteTrackTracker
from src.trackers.tracker_botsort import BotSortTracker
from src.trackers.tracker_ocsort import OCsortTracker
from src.trackers.anti_flicker import AntiFlickerFilter

try:
    from src.trackers.tracker_deepsort import DeepSortWrapper, DS_AVAILABLE
except ImportError:
    DS_AVAILABLE = False


# Clases de vehículos en COCO dataset
VEHICLE_CLASSES = {
    2: 'car',
    3: 'motorcycle', 
    5: 'bus',
    7: 'truck'
}

# Colores para cada tipo de vehículo
VEHICLE_COLORS = {
    2: (0, 255, 0),      # car - verde
    3: (255, 165, 0),    # motorcycle - naranja
    5: (255, 0, 0),      # bus - rojo
    7: (0, 165, 255)     # truck - azul
}


class VehicleDetector:
    """Detector especializado para vehículos"""
    
    def __init__(self, model_path: str = None, conf_threshold: float = 0.25, 
                 tracker_type: str = 'bytetrack', config: dict = None,
                 fps: float = 30.0, tracker_params: dict = None):
        """
        Inicializa el detector de vehículos
        
        Args:
            model_path: Ruta al modelo YOLO
            conf_threshold: Umbral de confianza (reducido a 0.25 para más detecciones)
            tracker_type: Tipo de tracker
            config: Diccionario de configuración (para static_filter)
            fps: Frames por segundo del video (para ajustes adaptativos)
            tracker_params: Parámetros adaptativos del tracker (calculados según FPS)
        """
        self.conf_threshold = conf_threshold
        self.tracker_type = tracker_type
        self.model = None
        self.tracker = None
        self.track_history = {}
        self.vehicle_classes = VEHICLE_CLASSES
        self._vehicle_class_ids = list(VEHICLE_CLASSES.keys())  # cacheado: evita recrear la lista cada frame
        self.fps = fps
        self.tracker_params = tracker_params or {}
        
        # Background subtractor deshabilitado por rendimiento (muy costoso)
        self.bg_subtractor = None  # cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
        # Umbral mínimo de movimiento dentro del bbox (fracción de píxels en movimiento)
        self.motion_threshold = 0.015  # Reducido a 1.5% para ser menos restrictivo
        
        # Sistema anti-estático: rastrear movimiento de cada track
        self.track_positions = {}  # {track_id: [(frame, center_x, center_y), ...]}
        self.static_tracks = set()  # IDs de tracks marcados como estáticos
        
        # Sistema de memoria para IDs perdidos temporalmente
        self.lost_tracks = {}  # {track_id: {'frame': last_frame, 'bbox': last_bbox, 'class': cls, 'position': (x,y)}}
        
        # Logging detallado por evento (desactivado por defecto: cada print() en el hot path
        # de video largo con muchos vehículos genera I/O síncrono que puede costar más que
        # el propio procesamiento del frame). Activar con config['tracking']['verbose'] = True.
        self.verbose = bool(config.get('tracking', {}).get('verbose', False)) if config else False
        
        # Calcular timeout adaptativo según FPS
        fps_ratio = fps / 30.0
        self.id_reuse_timeout = int(60 * fps_ratio)  # Ajustado por FPS
        
        # Leer parámetros del filtro estático desde config
        if config and 'tracking' in config and 'static_filter' in config['tracking']:
            sf = config['tracking']['static_filter']
            self.static_filter_enabled = sf.get('enabled', True)
            self.min_movement_threshold = sf.get('min_movement_pixels', 15)
            self.static_check_frames = sf.get('check_frames', 30)
            base_max_static = sf.get('max_static_frames', 90)
        else:
            # Valores por defecto MAS ESTRICTOS
            self.static_filter_enabled = True
            self.min_movement_threshold = 10  # Reducido de 15 a 10 (más estricto)
            self.static_check_frames = 20     # Reducido de 30 a 20 (detecta más rápido)
            base_max_static = 120             # Aumentado de 90 a 120 (más tolerante a pausas)
        
        # Ajustar max_static_time según FPS
        self.max_static_time = int(base_max_static * fps_ratio)
        
        # Configurar ruta del modelo
        if model_path is None:
            root_dir = Path(__file__).parent.parent.parent  # Subir a raíz del proyecto
            # Intentar yolov8m primero, fallback a yolov8n
            model_m = root_dir / 'data' / 'models' / 'yolov8m.pt'
            model_n = root_dir / 'data' / 'models' / 'yolov8n.pt'
            
            if os.path.exists(model_m):
                model_path = model_m
                print(f"📊 Usando YOLOv8m (medium) - Mayor precisión")
            elif os.path.exists(model_n):
                model_path = model_n
                print(f"⚡ Usando YOLOv8n (nano) - Más rápido")
            else:
                print(f"⚠️  No se encontró modelo YOLO en {root_dir / 'data' / 'models'}")
                model_path = model_n  # Intentar de todos modos
        
        # Detectar el mejor dispositivo disponible (GPU si existe) y si conviene FP16
        self.device = 'cpu'
        self.half = False
        try:
            import torch
            if torch.cuda.is_available():
                self.device = 'cuda:0'
                self.half = True  # FP16 en GPU: ~1.5-2x más rápido, sin pérdida notable de precisión
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = 'mps'
        except Exception:
            pass
        
        # Cargar modelo YOLO
        if ULTRALYTICS_AVAILABLE and os.path.exists(model_path):
            try:
                # Cargar modelo (Ultralytics maneja internamente el weights_only)
                self.model = YOLO(str(model_path))
                self.model.to(self.device)
                model_name = model_path.name if hasattr(model_path, 'name') else Path(model_path).name
                print(f"✓ Modelo YOLO cargado: {model_name}")
                print(f"  🖥️  Dispositivo: {self.device}" + (" (FP16)" if self.half else ""))
                if 'yolov8m' in str(model_path):
                    print(f"  📊 Usando YOLOv8 Medium - Mayor precisión, menos falsos positivos")
            except Exception as e:
                print(f"✗ Error cargando modelo YOLO: {e}")
                self.model = None
        
        # Inicializar tracker
        self._init_tracker()
    
    def _init_tracker(self):
        """Inicializa el tracker con parámetros adaptativos según FPS"""
        # Obtener parámetros adaptativos o usar valores por defecto
        params = self.tracker_params
        
        if self.tracker_type == 'ocsort':
            # OC-SORT: Diseñado específicamente para tráfico vehicular
            max_age = params.get('max_age', 60) if params else 60
            self.tracker = OCsortTracker(
                iou_threshold=params.get('iou_threshold', 0.28) if params else 0.28,
                max_age=max_age,
                min_hits=params.get('min_hits', 1) if params else 1,
                det_thresh=0.2,        # Umbral bajo para capturar más detecciones
                delta_t=1,             # 1 frame
                inertia=0.1            # 10% inercia (observation-centric, sigue detecciones)
            )
            print(f"✓ Tracker OC-SORT inicializado (🚗 optimizado para tráfico, max_age={max_age})")
        elif self.tracker_type == 'botsort':
            # BoT-SORT: El más preciso, evita duplicados y cambios de ID
            max_age = params.get('max_age', 40) if params else 40
            iou_threshold = params.get('iou_threshold', 0.4) if params else 0.4
            self.tracker = BotSortTracker(
                iou_threshold=iou_threshold,
                max_age=max_age,
                high_conf=params.get('high_conf', 0.25) if params else 0.25,
                low_conf=params.get('low_conf', 0.1) if params else 0.1,
                appearance_weight=params.get('appearance_weight', 0.5) if params else 0.5,
                proximity_threshold=params.get('proximity_threshold', 0.2) if params else 0.2
            )
            print(f"✓ Tracker BoT-SORT inicializado (max_age={max_age}, iou={iou_threshold:.2f})")
        elif self.tracker_type == 'deepsort' and DS_AVAILABLE:
            try:
                max_age = params.get('max_age', 30) if params else 30
                self.tracker = DeepSortWrapper(max_age=max_age)
                print(f"✓ Tracker DeepSort inicializado (max_age={max_age})")
            except Exception as e:
                print(f"✗ Error inicializando DeepSort: {e}")
                self.tracker_type = 'botsort'
                max_age = params.get('max_age', 40) if params else 40
                self.tracker = BotSortTracker(iou_threshold=0.4, max_age=max_age, high_conf=0.25, low_conf=0.1, appearance_weight=0.5, proximity_threshold=0.2)
        elif self.tracker_type == 'bytetrack':
            max_age = params.get('max_age', 30) if params else 30
            iou_threshold = params.get('iou_threshold', 0.5) if params else 0.5
            self.tracker = ByteTrackTracker(
                iou_threshold=iou_threshold,
                max_age=max_age,
                high_conf=params.get('high_conf', 0.5) if params else 0.5,
                low_conf=params.get('low_conf', 0.3) if params else 0.3
            )
            print(f"✓ Tracker ByteTrack inicializado (max_age={max_age})")
        else:
            # Por defecto usar BoT-SORT
            max_age = params.get('max_age', 40) if params else 40
            self.tracker = BotSortTracker(iou_threshold=0.4, max_age=max_age, high_conf=0.25, low_conf=0.1, appearance_weight=0.5, proximity_threshold=0.2)
            print(f"✓ Tracker BoT-SORT inicializado (por defecto, max_age={max_age})")
        
        # ==================== INICIALIZAR ANTI-FLICKER ====================
        self.anti_flicker = AntiFlickerFilter(
            memory_frames=60,           # Mantener 60 frames de memoria
            flicker_confidence=0.80,    # Umbral de confianza para re-asociación
            dedup_iou_threshold=0.5     # IoU mínimo para considerar duplicados
        )
        print("✓ Anti-Flicker Filter activado (deduplicación inteligente de IDs)")
    
    def detect_vehicles(self, frame: np.ndarray) -> List[List[float]]:
        """
        Detecta solo vehículos en un frame con supresión de duplicados
        
        Args:
            frame: Frame de video
            
        Returns:
            Lista de detecciones [xmin, ymin, xmax, ymax, confidence, class]
        """
        detections = []
        
        if self.model is not None:
            try:
                # OPTIMIZACIÓN: Reducir resolución para detección (mejora velocidad ~2-3x)
                # Mantener aspect ratio
                h, w = frame.shape[:2]
                target_w = 1280  # Reducir de 1920+ a 1280
                if w > target_w:
                    scale = target_w / w
                    new_h = int(h * scale)
                    frame_resized = cv2.resize(frame, (target_w, new_h))
                else:
                    frame_resized = frame
                    scale = 1.0
                
                results = self.model(
                    frame_resized, verbose=False, classes=self._vehicle_class_ids,
                    device=self.device, half=self.half
                )
                res = results[0]
                
                if hasattr(res, 'boxes') and res.boxes is not None:
                    data = res.boxes.data.cpu().numpy()
                    raw_detections = 0
                    frame_h = frame.shape[0] if frame is not None else None

                    for d in data:
                        xmin, ymin, xmax, ymax, confv, cls = d[:6]
                        
                        # IMPORTANTE: Escalar coordenadas de vuelta a resolución original
                        if scale != 1.0:
                            xmin /= scale
                            ymin /= scale
                            xmax /= scale
                            ymax /= scale
                        
                        cls_int = int(cls)
                        
                        # Filtrar solo vehículos
                        if cls_int in VEHICLE_CLASSES:
                            raw_detections += 1
                            if confv >= self.conf_threshold:
                                # Filtrar por tamaño mínimo (eliminar detecciones muy pequeñas)
                                w = xmax - xmin
                                h = ymax - ymin
                                area = w * h

                                # Área mínima por defecto (reducida para capturar más vehículos)
                                base_min_area = 400

                                # Si la detección está en la zona inferior del frame (suelo),
                                # permitir áreas aún más pequeñas (los objetos pueden estar parcialmente fuera)
                                if frame_h is not None and ymax >= frame_h * 0.75:
                                    min_area = 200
                                else:
                                    min_area = base_min_area

                                if area >= min_area:
                                    # Motion detection deshabilitado para mejor rendimiento
                                    detections.append([xmin, ymin, xmax, ymax, confv, cls_int])
                    
                    # Debug: mostrar detecciones cada 100 frames
                    if raw_detections > 0 and len(detections) == 0:
                        print(f"⚠️ Detecciones filtradas: {raw_detections} vehículos con confianza < {self.conf_threshold}")
                    
                    # Antes de NMS: hacer un pequeño boost de score para detecciones en la zona inferior
                    # Esto ayuda a que las detecciones parciales en el suelo no sean suprimidas
                    detections_for_nms = [list(d) for d in detections]
                    if frame_h is not None:
                        for dd in detections_for_nms:
                            _, _, _, y2, sc, _ = dd
                            if y2 >= frame_h * 0.75:
                                dd[4] = min(1.0, sc + 0.05)

                    # Aplicar NMS (IoU 0.3) usando puntuaciones boosteadas
                    kept = self._apply_nms(detections_for_nms, iou_threshold=0.3)

                    # Mapear detecciones filtradas de vuelta a las originales (mantener scores originales)
                    kept_boxes = set()
                    for k in kept:
                        bx = tuple([int(round(v)) for v in k[:4]])
                        kept_boxes.add(bx)

                    detections = [d for d in detections if tuple([int(round(v)) for v in d[:4]]) in kept_boxes]
                    
            except Exception as e:
                print(f"Error en detección: {e}")
        
        return detections
    
    def _apply_nms(self, detections: List[List[float]], iou_threshold: float = 0.4) -> List[List[float]]:
        """
        Aplica Non-Maximum Suppression para eliminar detecciones duplicadas
        
        Args:
            detections: Lista de detecciones
            iou_threshold: Umbral de IoU para considerar duplicados
            
        Returns:
            Lista filtrada de detecciones
        """
        if len(detections) == 0:
            return []
        
        boxes = np.array([d[:4] for d in detections])
        scores = np.array([d[4] for d in detections])
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        
        return [detections[i] for i in keep]
    
    def track_vehicles(self, detections: List[List[float]], frame: np.ndarray = None) -> List[Dict]:
        """
        Actualiza el tracker con las detecciones
        
        Args:
            detections: Lista de detecciones
            frame: Frame actual (requerido para BoT-SORT)
            
        Returns:
            Lista de tracks
        """
        if self.tracker is None:
            return []
        
        try:
            # BoT-SORT requiere el frame para extracción de características
            if self.tracker_type == 'botsort' and frame is not None:
                # Convertir detections a numpy array
                if len(detections) > 0:
                    dets_array = np.array(detections)
                else:
                    dets_array = np.empty((0, 6))
                
                # BoT-SORT retorna lista de tuplas (track_id, bbox, score, cls)
                botsort_results = self.tracker.update(dets_array, frame)
                
                # ==================== APLICAR ANTI-FLICKER ====================
                # Filtrar parpadeos y re-asociar IDs correctamente
                # Convertir primero a formato diccionario que espera process_tracks
                tracks_for_filter = []
                for track_id, bbox, score, cls in botsort_results:
                    tracks_for_filter.append({
                        'track_id': track_id,
                        'bbox': bbox.tolist() if isinstance(bbox, np.ndarray) else bbox,
                        'score': float(score),
                        'class': int(cls)
                    })
                
                # Procesar con anti-flicker
                tracks_for_filter = self.anti_flicker.process_tracks(tracks_for_filter)
                
                # Convertir de vuelta a tuplas para mantener compatibilidad
                botsort_results = []
                for track in tracks_for_filter:
                    bbox = np.array(track['bbox']) if isinstance(track['bbox'], list) else track['bbox']
                    botsort_results.append((
                        track['track_id'],
                        bbox,
                        track['score'],
                        track['class']
                    ))
                
                # Convertir a formato estándar
                tracks = []
                for track_id, bbox, score, cls in botsort_results:
                    tracks.append({
                        'track_id': track_id,
                        'bbox': bbox.tolist(),
                        'score': float(score),
                        'class': int(cls)
                    })
                return tracks
            else:
                # Otros trackers (ByteTrack, SORT, DeepSORT)
                tracks = self.tracker.update(detections)
                
                # ==================== APLICAR ANTI-FLICKER TAMBIÉN PARA OTROS TRACKERS ====================
                # Convertir a formato compatible con anti_flicker si es necesario
                if tracks and len(tracks) > 0:
                    # Verificar formato y convertir a tuplas si es necesario
                    track_list = []
                    for track in tracks:
                        if isinstance(track, dict):
                            # Formato diccionario
                            bbox = track.get('bbox', [0, 0, 0, 0])
                            if isinstance(bbox, list):
                                bbox = np.array(bbox)
                            track_list.append((
                                track.get('track_id'),
                                bbox,
                                track.get('score', 0.0),
                                track.get('class', 2)
                            ))
                        elif isinstance(track, (tuple, list)) and len(track) >= 4:
                            track_list.append(tuple(track[:4]))
                    
                    # Aplicar anti-flicker (process_tracks espera lista de diccionarios)
                    if track_list:
                        dict_tracks = []
                        for track_id, bbox, score, cls in track_list:
                            dict_tracks.append({
                                'track_id': track_id,
                                'bbox': bbox.tolist() if isinstance(bbox, np.ndarray) else bbox,
                                'score': float(score),
                                'class': int(cls)
                            })
                        
                        dict_tracks = self.anti_flicker.process_tracks(dict_tracks)
                        
                        # Convertir de vuelta
                        track_list = []
                        for track in dict_tracks:
                            bbox = np.array(track['bbox']) if isinstance(track['bbox'], list) else track['bbox']
                            track_list.append((
                                track['track_id'],
                                bbox,
                                track['score'],
                                track['class']
                            ))
                        
                        # Convertir de vuelta a formato original
                        tracks = []
                        for track_id, bbox, score, cls in track_list:
                            tracks.append({
                                'track_id': track_id,
                                'bbox': bbox.tolist() if isinstance(bbox, np.ndarray) else bbox,
                                'score': float(score),
                                'class': int(cls)
                            })
                
                return tracks
        except Exception as e:
            print(f"Error en tracking: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def update_history(self, frame_idx: int, tracks: List[Dict]):
        """Actualiza el historial de tracks y verifica movimiento"""
        # Obtener IDs activos en este frame
        active_ids = set()
        
        for track in tracks:
            tid = track.get('track_id')
            if tid is None:
                continue
            
            active_ids.add(tid)
            
            # Si este ID estaba en lost_tracks, quitarlo (reapareció!)
            if tid in self.lost_tracks:
                if self.verbose:
                    print(f"✅ Track {tid} REAPARECIÓ - manteniendo mismo ID")
                del self.lost_tracks[tid]
            
            bbox = track.get('bbox')
            cls = track.get('class', 2)  # default car
            
            # Calcular centro del bbox
            if bbox and len(bbox) >= 4:
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                
                # Actualizar posiciones del track
                if tid not in self.track_positions:
                    self.track_positions[tid] = []
                self.track_positions[tid].append((frame_idx, center_x, center_y))
                
                # Mantener solo últimas N posiciones para verificar movimiento
                max_history = self.max_static_time
                if len(self.track_positions[tid]) > max_history:
                    self.track_positions[tid] = self.track_positions[tid][-max_history:]
                
                # Verificar si el track está estático
                self._check_if_static(tid, frame_idx)
            
            # Solo actualizar historial si NO es estático
            if tid not in self.static_tracks:
                if tid not in self.track_history:
                    self.track_history[tid] = {
                        'first_frame': frame_idx,
                        'last_frame': frame_idx,
                        'bboxes': {frame_idx: bbox},
                        'class': cls,
                        'vehicle_type': VEHICLE_CLASSES.get(cls, 'unknown')
                    }
                else:
                    self.track_history[tid]['last_frame'] = frame_idx
                    self.track_history[tid]['bboxes'][frame_idx] = bbox
        
        # Gestionar tracks perdidos
        self.manage_lost_tracks(frame_idx, active_ids)
    
    def _check_if_static(self, track_id: int, current_frame: int):
        """
        Verifica si un track está completamente ESTÁTICO (sin movimiento)
        Da beneficio de la duda a paradas temporales durante movimiento
        
        Args:
            track_id: ID del track
            current_frame: Frame actual
        """
        # Si el filtro está deshabilitado, no hacer nada
        if not self.static_filter_enabled:
            return
            
        if track_id not in self.track_positions:
            return
        
        positions = self.track_positions[track_id]
        
        # Necesitamos al menos static_check_frames para verificar
        if len(positions) < self.static_check_frames:
            return
        
        # Obtener últimas N posiciones
        recent_positions = positions[-self.static_check_frames:]
        
        # Calcular movimiento total en X e Y
        first_pos = recent_positions[0]
        last_pos = recent_positions[-1]
        
        dx = abs(last_pos[1] - first_pos[1])  # Diferencia en X
        dy = abs(last_pos[2] - first_pos[2])  # Diferencia en Y
        total_movement = (dx**2 + dy**2) ** 0.5  # Distancia euclidiana
        
        # NUEVO: Verificar movimiento ACUMULADO (suma de todos los desplazamientos)
        # Esto detecta mejor objetos que vibran/oscilan pero no se mueven realmente
        accumulated_movement = 0
        for i in range(1, len(recent_positions)):
            prev = recent_positions[i-1]
            curr = recent_positions[i]
            step_dx = abs(curr[1] - prev[1])
            step_dy = abs(curr[2] - prev[2])
            accumulated_movement += (step_dx**2 + step_dy**2) ** 0.5
        
        # Promediar movimiento acumulado
        avg_movement_per_frame = accumulated_movement / len(recent_positions)
        
        # Criterio ESTRICTO: Ambos deben ser bajos para marcar como estático
        # - Movimiento total bajo (no se ha desplazado)
        # - Movimiento promedio bajo (no se mueve consistentemente)
        is_truly_static = (total_movement < self.min_movement_threshold and 
                          avg_movement_per_frame < 2.0)  # Menos de 2px por frame en promedio
        
        if is_truly_static:
            # Verificar si ha estado estático durante mucho tiempo
            static_duration = len(positions) if track_id in self.static_tracks else self.static_check_frames
            
            # Solo marcar como estático si lleva MUCHO tiempo sin moverse
            # Esto da "beneficio de la duda" a paradas temporales
            if static_duration >= self.static_check_frames * 2:  # Doble del tiempo mínimo
                if track_id not in self.static_tracks:
                    self.static_tracks.add(track_id)
                    if self.verbose:
                        print(f"⚠️  Track {track_id} marcado como ESTÁTICO (mov: {total_movement:.1f}px, avg: {avg_movement_per_frame:.2f}px/f, frames: {static_duration})")
        else:
            # Si se vuelve a mover, quitar de estáticos INMEDIATAMENTE
            if track_id in self.static_tracks:
                self.static_tracks.discard(track_id)
                if self.verbose:
                    print(f"✓ Track {track_id} REACTIVADO (mov: {total_movement:.1f}px, avg: {avg_movement_per_frame:.2f}px/f)")
    
    def filter_static_tracks(self, tracks: List[Dict]) -> List[Dict]:
        """
        Filtra tracks estáticos de la lista
        
        Args:
            tracks: Lista de tracks
            
        Returns:
            Lista de tracks filtrada (sin estáticos)
        """
        # Si el filtro está deshabilitado, devolver todos los tracks
        if not self.static_filter_enabled:
            return tracks
            
        filtered = []
        for track in tracks:
            tid = track.get('track_id')
            if tid is not None and tid not in self.static_tracks:
                filtered.append(track)
        
        return filtered
    
    def manage_lost_tracks(self, current_frame: int, active_track_ids: set):
        """
        Gestiona tracks que desaparecieron temporalmente para evitar reasignación de IDs
        
        Args:
            current_frame: Frame actual
            active_track_ids: Set de IDs actualmente detectados
        """
        # Identificar IDs que estaban activos pero ya no están
        all_known_ids = set(self.track_history.keys())
        disappeared_ids = all_known_ids - active_track_ids
        
        # Agregar a lost_tracks si no están ahí
        for tid in disappeared_ids:
            if tid not in self.lost_tracks and tid in self.track_history:
                history = self.track_history[tid]
                last_frame = history['last_frame']
                
                # Solo considerar "perdidos" si desapareció recientemente
                if current_frame - last_frame <= 5:  # Máximo 5 frames de diferencia
                    last_bbox = list(history['bboxes'].values())[-1] if history['bboxes'] else None
                    if last_bbox:
                        cx = (last_bbox[0] + last_bbox[2]) / 2
                        cy = (last_bbox[1] + last_bbox[3]) / 2
                        self.lost_tracks[tid] = {
                            'frame': last_frame,
                            'bbox': last_bbox,
                            'class': history['class'],
                            'position': (cx, cy)
                        }
                        if self.verbose:
                            print(f"🔍 Track {tid} marcado como PERDIDO temporalmente (frame {last_frame})")
        
        # Limpiar IDs perdidos que excedieron el timeout
        expired_ids = []
        for tid, info in self.lost_tracks.items():
            if current_frame - info['frame'] > self.id_reuse_timeout:
                expired_ids.append(tid)
        
        for tid in expired_ids:
            del self.lost_tracks[tid]
            if self.verbose:
                print(f"❌ Track {tid} liberado después de {self.id_reuse_timeout} frames sin detectar")
    
    def draw_tracks(self, frame: np.ndarray, tracks: List[Dict]) -> np.ndarray:
        """
        Dibuja los tracks en el frame con colores por tipo de vehículo
        
        Args:
            frame: Frame original
            tracks: Lista de tracks
            
        Returns:
            Frame anotado
        """
        output = frame.copy()
        
        for track in tracks:
            tid = track.get('track_id')
            if tid is None:
                continue
            
            bbox = track.get('bbox')
            score = track.get('score')
            cls = track.get('class', 2)
            
            # Validar bbox
            if bbox is None or len(bbox) < 4:
                continue
            
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            
            # Color según tipo de vehículo
            color = VEHICLE_COLORS.get(cls, (0, 255, 0))
            
            # Dibujar bounding box con grosor más visible
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
            
            # Preparar texto
            vehicle_type = VEHICLE_CLASSES.get(cls, 'vehicle')
            label = f"ID:{tid} {vehicle_type}"
            conf_text = f"{score:.2f}" if score is not None else "N/A"
            
            # Fondo para el texto principal
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Dibujar fondo del texto
            cv2.rectangle(
                output,
                (x1, y1 - text_height - 10),
                (x1 + text_width + 10, y1),
                color,
                -1
            )
            
            # Texto principal (ID y tipo)
            cv2.putText(
                output,
                label,
                (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            
            # Texto de confianza (pequeño, en la esquina inferior)
            cv2.putText(
                output,
                conf_text,
                (x1 + 5, y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )
            
            # Dibujar punto central para trayectoria
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            cv2.circle(output, (cx, cy), 4, color, -1)
        
        # Agregar contador en la esquina
        total_vehicles = len(tracks)
        counter_text = f"Vehiculos en pantalla: {total_vehicles}"
        
        cv2.rectangle(output, (10, 10), (400, 50), (0, 0, 0), -1)
        cv2.putText(
            output,
            counter_text,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        return output
    
    def reset_history(self):
        """Reinicia el historial"""
        self.track_history = {}
        if self.tracker:
            self._init_tracker()
    
    def get_statistics(self) -> Dict:
        """
        Obtiene estadísticas del procesamiento
        
        Returns:
            Diccionario con estadísticas
        """
        total_tracks = len(self.track_history)
        
        if total_tracks == 0:
            return {
                'total_vehicles': 0,
                'avg_duration': 0,
                'max_duration': 0,
                'min_duration': 0,
                'by_type': {}
            }
        
        durations = []
        by_type = {}
        
        for tid, info in self.track_history.items():
            duration = info['last_frame'] - info['first_frame'] + 1
            durations.append(duration)
            
            vehicle_type = info.get('vehicle_type', 'unknown')
            by_type[vehicle_type] = by_type.get(vehicle_type, 0) + 1
        
        return {
            'total_vehicles': total_tracks,
            'avg_duration': sum(durations) / len(durations),
            'max_duration': max(durations),
            'min_duration': min(durations),
            'by_type': by_type
        }

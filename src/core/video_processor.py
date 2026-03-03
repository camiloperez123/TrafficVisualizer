#!/usr/bin/env python3
"""
Video Processor - Módulo de procesamiento de video con detección y tracking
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

from src.trackers.tracker_sort import SortTracker
from src.trackers.tracker_bytetrack import ByteTrackTracker

try:
    from src.trackers.tracker_deepsort import DeepSortWrapper, DS_AVAILABLE
except ImportError:
    DS_AVAILABLE = False


class VideoProcessor:
    """Procesador de video con detección YOLO y tracking multi-objeto"""
    
    def __init__(self, model_path: str = None, conf_threshold: float = 0.3, 
                 tracker_type: str = 'bytetrack'):
        """
        Inicializa el procesador de video
        
        Args:
            model_path: Ruta al modelo YOLO (por defecto usa assets/models/yolov8n.pt)
            conf_threshold: Umbral de confianza para detecciones
            tracker_type: Tipo de tracker ('bytetrack', 'sort', 'deepsort')
        """
        self.conf_threshold = conf_threshold
        self.tracker_type = tracker_type
        self.model = None
        self.tracker = None
        self.track_history = {}
        
        # Configurar ruta del modelo
        if model_path is None:
            root_dir = Path(__file__).parent.parent
            model_path = root_dir / 'data' / 'models' / 'yolov8n.pt'
        
        # Cargar modelo YOLO
        if ULTRALYTICS_AVAILABLE and os.path.exists(model_path):
            try:
                self.model = YOLO(str(model_path))
                print(f"Modelo YOLO cargado: {model_path}")
            except Exception as e:
                print(f"Error cargando modelo YOLO: {e}")
                self.model = None
        
        # Inicializar tracker
        self._init_tracker()
    
    def _init_tracker(self):
        """Inicializa el tracker según el tipo seleccionado"""
        if self.tracker_type == 'deepsort' and DS_AVAILABLE:
            try:
                self.tracker = DeepSortWrapper(max_age=30)
                print("Tracker DeepSort inicializado")
            except Exception as e:
                print(f"Error inicializando DeepSort: {e}")
                self.tracker_type = 'bytetrack'
                self.tracker = ByteTrackTracker(iou_threshold=0.3, max_age=30)
        elif self.tracker_type == 'sort':
            self.tracker = SortTracker(iou_threshold=0.3, max_age=30)
            print("Tracker SORT inicializado")
        else:  # bytetrack por defecto
            self.tracker = ByteTrackTracker(iou_threshold=0.3, max_age=30)
            print("Tracker ByteTrack inicializado")
    
    def detect_frame(self, frame: np.ndarray) -> List[List[float]]:
        """
        Detecta objetos en un frame
        
        Args:
            frame: Frame de video (numpy array)
            
        Returns:
            Lista de detecciones [xmin, ymin, xmax, ymax, confidence]
        """
        detections = []
        
        if self.model is not None:
            try:
                results = self.model(frame, verbose=False)
                res = results[0]
                
                if hasattr(res, 'boxes') and res.boxes is not None:
                    data = res.boxes.data.cpu().numpy()
                    for d in data:
                        xmin, ymin, xmax, ymax, confv, cls = d[:6]
                        if confv >= self.conf_threshold:
                            detections.append([xmin, ymin, xmax, ymax, confv, int(cls)])
            except Exception as e:
                print(f"Error en detección: {e}")
        
        return detections
    
    def track_frame(self, detections: List[List[float]]) -> List[Dict]:
        """
        Actualiza el tracker con las detecciones
        
        Args:
            detections: Lista de detecciones del frame actual
            
        Returns:
            Lista de tracks con formato {'track_id', 'bbox', 'score', 'class'}
        """
        if self.tracker is None:
            return []
        
        try:
            tracks = self.tracker.update(detections)
            return tracks
        except Exception as e:
            print(f"Error en tracking: {e}")
            return []
    
    def update_history(self, frame_idx: int, tracks: List[Dict]):
        """
        Actualiza el historial de tracks
        
        Args:
            frame_idx: Número de frame actual
            tracks: Lista de tracks detectados
        """
        for track in tracks:
            tid = track.get('track_id')
            if tid is None:
                continue
            
            bbox = track.get('bbox')
            cls = track.get('class', 0)
            
            if tid not in self.track_history:
                self.track_history[tid] = {
                    'first_frame': frame_idx,
                    'last_frame': frame_idx,
                    'bboxes': {frame_idx: bbox},
                    'class': cls
                }
            else:
                self.track_history[tid]['last_frame'] = frame_idx
                self.track_history[tid]['bboxes'][frame_idx] = bbox
    
    def draw_tracks(self, frame: np.ndarray, tracks: List[Dict]) -> np.ndarray:
        """
        Dibuja los tracks en el frame
        
        Args:
            frame: Frame original
            tracks: Lista de tracks
            
        Returns:
            Frame anotado
        """
        output = frame.copy()
        
        try:
            import supervision as sv
            
            if len(tracks) == 0:
                return output
            
            # Construir arrays para supervision
            xyxy_list = []
            class_id_list = []
            confidence_list = []
            tracker_id_list = []
            
            for t in tracks:
                tid = t.get('track_id')
                if tid is None:
                    continue
                
                bbox = t.get('bbox')
                score = t.get('score', 0.0)
                cls = t.get('class', 0)
                
                x1, y1, x2, y2 = [float(v) for v in bbox]
                xyxy_list.append([x1, y1, x2, y2])
                class_id_list.append(int(cls))
                confidence_list.append(float(score))
                tracker_id_list.append(int(tid))
            
            if len(xyxy_list) == 0:
                return output
            
            # Crear detecciones
            detections = sv.Detections(
                xyxy=np.array(xyxy_list),
                class_id=np.array(class_id_list),
                confidence=np.array(confidence_list),
                tracker_id=np.array(tracker_id_list)
            )
            
            # Anotar
            box_annotator = sv.BoxAnnotator(thickness=2)
            label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
            
            labels = [f"ID:{tid} ({conf:.2f})" 
                     for tid, conf in zip(tracker_id_list, confidence_list)]
            
            output = box_annotator.annotate(output, detections)
            output = label_annotator.annotate(output, detections, labels=labels)
            
        except ImportError:
            # Fallback a OpenCV
            for t in tracks:
                tid = t.get('track_id')
                if tid is None:
                    continue
                
                bbox = t.get('bbox')
                score = t.get('score', 0.0)
                cls = t.get('class', 0)
                
                x1, y1, x2, y2 = [int(round(v)) for v in bbox]
                color = (0, 255, 0)
                
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                label = f"ID:{tid} {score:.2f}"
                cv2.putText(output, label, (x1, max(10, y1-5)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return output
    
    def reset_history(self):
        """Reinicia el historial de tracks"""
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
                'min_duration': 0
            }
        
        durations = []
        for tid, info in self.track_history.items():
            duration = info['last_frame'] - info['first_frame'] + 1
            durations.append(duration)
        
        return {
            'total_vehicles': total_tracks,
            'avg_duration': sum(durations) / len(durations),
            'max_duration': max(durations),
            'min_duration': min(durations)
        }

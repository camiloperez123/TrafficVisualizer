"""
Motion-Based Tracking Predictor
Enfoque alternativo: usar movimiento predictivo en lugar de buffer grande
- Detecta objetos en movimiento activo
- Predice posición futura basada en velocidad
- Usa menos memoria (20 frames en lugar de 90)
- Más sostenido en movimiento constante
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import deque
import math


class MotionModel:
    """Modelo de movimiento para predicción de trayectoria"""

    def __init__(self, max_history: int = 20):
        """
        Args:
            max_history: Máximo de posiciones a mantener (default 20 = ~0.67s @ 30fps)
        """
        self.max_history = max_history
        self.position_history = deque(maxlen=max_history)
        self.velocity = np.array([0.0, 0.0])  # [vx, vy]
        self.speed = 0.0  # Magnitud de velocidad
        self.confidence = 0.0  # Confianza en la predicción
        self.stationary_frames = 0

    def update(self, bbox: np.ndarray) -> None:
        """Actualiza modelo con nueva detección"""
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        current_pos = np.array([cx, cy])

        if len(self.position_history) > 0:
            prev_pos = self.position_history[-1]
            delta = current_pos - prev_pos

            # Velocidad con suavizado exponencial (EMA)
            alpha = 0.5  # Factor de suavizado
            self.velocity = alpha * delta + (1 - alpha) * self.velocity
            self.speed = np.linalg.norm(self.velocity)

            # Si se mueve poco, incrementar contador
            if self.speed < 2.0:  # pixels per frame
                self.stationary_frames += 1
            else:
                self.stationary_frames = 0
                self.confidence = min(1.0, self.confidence + 0.1)  # Aumentar confianza en movimiento

        self.position_history.append(current_pos)

        # Reducir confianza si lleva parado mucho tiempo
        if self.stationary_frames > 15:
            self.confidence *= 0.95

    def predict_position(self, frames_ahead: int = 1) -> np.ndarray:
        """Predice posición futura basada en velocidad"""
        if len(self.position_history) == 0:
            return None

        last_pos = self.position_history[-1]
        predicted = last_pos + self.velocity * frames_ahead
        return predicted

    def is_moving(self) -> bool:
        """¿Está en movimiento activo?"""
        return self.speed > 2.0 and self.stationary_frames < 5

    def get_trajectory(self) -> List[np.ndarray]:
        """Retorna historial de posiciones"""
        return list(self.position_history)


class MotionPredictor:
    """
    Sistema de predicción basado en movimiento
    Alternativa más eficiente a anti_flicker.py
    """

    def __init__(self, memory_frames: int = 20, motion_threshold: float = 0.5):
        """
        Args:
            memory_frames: Frames a mantener en memoria (reducido de 90)
            motion_threshold: Confianza mínima para considerar match válido (reducido a 0.5)
        """
        self.memory_frames = memory_frames
        self.motion_threshold = motion_threshold

        # {track_id: {'model': MotionModel, 'bbox': bbox, 'class': class, 'last_frame': frame_idx}}
        self.active_tracks = {}

        # Historial de tracks para recuperación
        self.recent_lost_tracks = {}  # {track_id: info}

    def process_frame(self, detections: List[Dict], frame_idx: int = 0) -> List[Dict]:
        """
        Procesa detecciones y busca matches con tracks existentes basado en movimiento

        Args:
            detections: Lista de detecciones nuevas {bbox, score, class}
            frame_idx: Índice del frame actual

        Returns:
            Detecciones con track_id asignados
        """
        assigned = set()
        updated_detections = []

        # 1. Intentar asociar con tracks activos basado en predicción de movimiento
        for det_idx, detection in enumerate(detections):
            best_track_id = None
            best_score = 0.0

            bbox = np.array(detection['bbox'])
            det_class = detection.get('class', 0)
            det_confidence = detection.get('score', 0.0)

            for track_id, track_info in self.active_tracks.items():
                # Mismo tipo de objeto
                if track_info['class'] != det_class:
                    continue

                # ¿Cuánto tiempo hace que no se ve?
                frames_since_seen = frame_idx - track_info['last_frame']
                if frames_since_seen > 10:  # Más de 10 frames, probablemente otro objeto
                    continue

                # Obtener predicción del modelo
                motion_model = track_info['model']

                # Si está en movimiento, usar predicción
                if motion_model.is_moving():
                    predicted_pos = motion_model.predict_position(frames_ahead=frames_since_seen)
                    match_score = self._match_score_moving(
                        bbox,
                        motion_model,
                        predicted_pos,
                        frames_since_seen
                    )
                else:
                    # Si no se mueve, usar IoU simple
                    prev_bbox = track_info['bbox']
                    iou = self._compute_iou(bbox, prev_bbox)
                    match_score = iou

                if match_score > best_score:
                    best_score = match_score
                    best_track_id = track_id

            # Asignar a mejor track o crear nuevo
            if best_score >= self.motion_threshold and best_track_id is not None:
                # Actualizar track existente
                assigned.add(best_track_id)
                self.active_tracks[best_track_id]['bbox'] = bbox
                self.active_tracks[best_track_id]['last_frame'] = frame_idx
                self.active_tracks[best_track_id]['model'].update(bbox)

                detection['track_id'] = best_track_id
                updated_detections.append(detection)
            else:
                # Crear nuevo track
                new_track_id = self._get_new_track_id()
                motion_model = MotionModel(max_history=self.memory_frames)
                motion_model.update(bbox)

                self.active_tracks[new_track_id] = {
                    'bbox': bbox,
                    'class': det_class,
                    'last_frame': frame_idx,
                    'model': motion_model,
                    'created_frame': frame_idx
                }

                detection['track_id'] = new_track_id
                updated_detections.append(detection)

        # 2. Mantener tracks no asignados temporalmente (en caso de oclusión breve)
        unassigned_tracks = []
        for track_id in list(self.active_tracks.keys()):
            if track_id not in assigned:
                frames_since = frame_idx - self.active_tracks[track_id]['last_frame']

                if frames_since <= 15:  # Mantener 15 frames sin detección (antes 5)
                    # Mantener vivo pero no crear ghost
                    unassigned_tracks.append(track_id)
                else:
                    # Mover a recent_lost para posible recuperación
                    if frames_since <= 30:
                        self.recent_lost_tracks[track_id] = self.active_tracks[track_id]
                    del self.active_tracks[track_id]

        return updated_detections

    def _match_score_moving(self, current_bbox: np.ndarray,
                           motion_model: MotionModel,
                           predicted_pos: np.ndarray,
                           frames_since: int) -> float:
        """
        Score de matching para objeto en movimiento
        Basa en: distancia a posición predicha + coherencia de movimiento
        """
        current_cx = (current_bbox[0] + current_bbox[2]) / 2
        current_cy = (current_bbox[1] + current_bbox[3]) / 2
        current_pos = np.array([current_cx, current_cy])

        # Distancia a posición predicha
        if predicted_pos is None:
            return 0.0

        dist = np.linalg.norm(current_pos - predicted_pos)
        w = (current_bbox[2] - current_bbox[0])
        h = (current_bbox[3] - current_bbox[1])
        box_size = np.sqrt(w * h)

        # Normalizar distancia (cuántas "anchuras de caja" de distancia)
        normalized_dist = dist / max(box_size, 1.0)

        # Score basado en distancia (más cerca = más score)
        distance_score = max(0.0, 1.0 - normalized_dist / 5.0)

        # Bonus si el movimiento es coherente
        trajectory = motion_model.get_trajectory()
        trajectory_coherence = 1.0
        if len(trajectory) > 2:
            # Verificar que último movimiento es consistente
            last_delta = trajectory[-1] - trajectory[-2]
            expected_delta = motion_model.velocity
            if np.linalg.norm(expected_delta) > 1.0:
                delta_sim = 1.0 - np.linalg.norm(last_delta - expected_delta) / (np.linalg.norm(expected_delta) + 1.0)
                trajectory_coherence = np.clip(delta_sim, 0.5, 1.0)

        # Combo score
        combined = 0.7 * distance_score + 0.3 * trajectory_coherence

        # Penalty si lleva mucho sin verse
        occlusion_penalty = 0.95 ** frames_since

        return combined * occlusion_penalty

    def _compute_iou(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """Calcula IoU entre dos bboxes"""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2

        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)

        inter_w = max(0, xi_max - xi_min)
        inter_h = max(0, yi_max - yi_min)
        inter = inter_w * inter_h

        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0.0

    def _get_new_track_id(self) -> int:
        """Genera nuevo ID único"""
        if not self.active_tracks:
            return 1
        return max(self.active_tracks.keys()) + 1

    def get_statistics(self) -> Dict:
        """Retorna estadísticas del sistema"""
        moving_count = sum(1 for t in self.active_tracks.values() if t['model'].is_moving())
        stationary_count = len(self.active_tracks) - moving_count

        return {
            'active_tracks': len(self.active_tracks),
            'moving_objects': moving_count,
            'stationary_objects': stationary_count,
            'memory_usage_frames': self.memory_frames,
            'lost_tracks_available': len(self.recent_lost_tracks)
        }

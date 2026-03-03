"""
Anti-Flicker Module - Deduplicación de IDs y re-asociación inteligente
Detecta cuando dos detecciones son probablemente el mismo objeto (parpadeo/oclusión)
y unifica sus IDs para evitar cambios abruptos.
"""

import numpy as np
from typing import List, Dict, Tuple, Set
from collections import defaultdict


def iou(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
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


def appearance_distance(features1: np.ndarray, features2: np.ndarray) -> float:
    """
    Calcula distancia de apariencia (cosine distance)
    Retorna valor entre 0 (idéntico) y 2 (muy diferente)
    """
    if features1 is None or features2 is None:
        return 1.5  # Sin features, distancia media

    norm1 = np.linalg.norm(features1)
    norm2 = np.linalg.norm(features2)

    if norm1 == 0 or norm2 == 0:
        return 1.5

    # Cosine similarity (0 a 1, donde 1=idéntico)
    similarity = np.dot(features1, features2) / (norm1 * norm2)
    # Convertir a distancia (0=idéntico, 1=muy diferente)
    return 1.0 - np.clip(similarity, -1, 1)


class TrackMemory:
    """Memoria de tracks recientes para detectar parpadeos"""

    def __init__(self, max_memory: int = 60, flicker_threshold: float = 0.7):
        """
        Args:
            max_memory: Máximo de frames para mantener en memoria
            flicker_threshold: Score mínimo para considerar re-asociación (0-1)
        """
        self.max_memory = max_memory
        self.flicker_threshold = flicker_threshold

        # Historial de tracks recientes
        # {track_id: {'frame': int, 'bbox': [x1,y1,x2,y2], 'class': int, 'features': np.array}}
        self.recent_tracks = {}

        # Mapeo de IDs que fueron fusionados
        # {new_id: original_id} para mantener coherencia
        self.id_mapping = {}

        # Frame actual
        self.current_frame = 0

    def add_track(self, track_id: int, bbox: List[float], cls: int,
                  features: np.ndarray = None, frame_idx: int = None):
        """Añade o actualiza un track en memoria"""
        if frame_idx is not None:
            self.current_frame = frame_idx

        self.recent_tracks[track_id] = {
            'frame': self.current_frame,
            'bbox': np.array(bbox),
            'class': cls,
            'features': features
        }

        # Limpiar tracks muy antiguos
        self._cleanup_old_tracks()

    def _cleanup_old_tracks(self):
        """Elimina tracks que expiraron"""
        expired = [tid for tid, info in self.recent_tracks.items()
                   if self.current_frame - info['frame'] > self.max_memory]
        for tid in expired:
            del self.recent_tracks[tid]

    def find_duplicate_id(self, bbox: List[float], cls: int,
                          features: np.ndarray = None) -> Tuple[int, float]:
        """
        Busca si una detección podría ser un track que ya existe con otro ID
        (detecta parpadeos/oclusiones)

        Args:
            bbox: Bounding box actual [x1, y1, x2, y2]
            cls: Clase de objeto
            features: Características visuales (opcional)

        Returns:
            (best_match_id, confidence) o (None, 0.0) si no hay match
        """
        best_match_id = None
        best_score = 0.0

        bbox = np.array(bbox)

        for track_id, info in self.recent_tracks.items():
            # Filtro 1: Mismo tipo de vehículo
            if info['class'] != cls:
                continue

            # Filtro 2: IoU razonable (bbox se superpone)
            track_bbox = info['bbox']
            iou_score = iou(bbox, track_bbox)

            if iou_score < 0.3:  # Muy separados, no es el mismo
                continue

            # Filtro 3: Proximidad temporal (no es del futuro)
            time_diff = self.current_frame - info['frame']

            if time_diff < 1:  # Frame anterior o actual, ignorar (ya debería estar matched)
                continue

            if time_diff > 20:  # Más de 20 frames atrás, probablemente diferente objeto (increased from 15)
                continue

            # Filtro 4: Apariencia visual (si está disponible)
            appearance_score = 1.0  # Default: sin información
            if features is not None and info['features'] is not None:
                dist = appearance_distance(features, info['features'])
                appearance_score = max(0.0, 1.0 - dist)  # 0=totalmente diferente, 1=idéntico

            # Combinar scores: 70% IoU + 30% apariencia (IoU más importante para reducir FPs)
            combined_score = (0.7 * iou_score) + (0.3 * appearance_score)

            # Bonus por proximidad temporal: tracks recientes son más probables
            if time_diff <= 3:  # Últimos 3 frames son muy probables
                combined_score = min(1.0, combined_score + 0.15)

            if combined_score > best_score:
                best_score = combined_score
                best_match_id = track_id

        # Solo retornar si la confianza es alta
        if best_score >= self.flicker_threshold:
            return best_match_id, best_score

        return None, 0.0


class AntiFlickerFilter:
    """
    Filtro anti-parpadeo que detecta y corrige IDs duplicados

    Ventajas:
    - Evita cambios abruptos de ID cuando hay oclusiones breves
    - Unifica tracks que se separan temporalmente
    - Mantiene coherencia visual de IDs
    """

    def __init__(self, memory_frames: int = 60, flicker_confidence: float = 0.80,
                 dedup_iou_threshold: float = 0.5):
        """
        Args:
            memory_frames: Cuántos frames mantener en memoria
            flicker_confidence: Umbral de confianza para re-asociación (0-1)
            dedup_iou_threshold: IoU mínimo para considerar tracks como duplicados
        """
        self.memory = TrackMemory(max_memory=memory_frames,
                                 flicker_threshold=flicker_confidence)
        self.dedup_iou_threshold = dedup_iou_threshold

        # Mapeo de IDs duplicados encontrados en este frame
        # {original_id: [duplicated_ids]}
        self.current_duplicates = defaultdict(list)

        # Historial de cambios de ID para logging
        self.id_changes = []

    def process_tracks(self, tracks: List[Dict], frame_idx: int = None,
                      features_dict: Dict[int, np.ndarray] = None) -> List[Dict]:
        """
        Procesa lista de tracks para eliminar duplicados y corregir IDs

        Args:
            tracks: Lista de tracks {'track_id', 'bbox', 'score', 'class'}
            frame_idx: Índice del frame actual
            features_dict: Dict {track_id: features} para apariencia (opcional)

        Returns:
            Lista de tracks corregida
        """
        if frame_idx is not None:
            self.memory.current_frame = frame_idx

        self.current_duplicates.clear()

        # Paso 1: Buscar si algún track actual es probablemente un parpadeo
        # de un track reciente que desapareció
        track_remap = {}  # {current_id: assigned_id}
        assigned_ids = set()

        for track in tracks:
            track_id = track['track_id']
            bbox = track['bbox']
            cls = track.get('class', 2)
            features = None

            if features_dict and track_id in features_dict:
                features = features_dict[track_id]

            # Buscar si este track es parpadeo de uno anterior
            duplicate_id, confidence = self.memory.find_duplicate_id(bbox, cls, features)

            if duplicate_id is not None and duplicate_id not in assigned_ids:
                # Es probable parpadeo: reasignar al ID anterior
                print(f"🔄 Anti-flicker: Track {track_id} → {duplicate_id} (conf: {confidence:.2f})")
                track_remap[track_id] = duplicate_id
                assigned_ids.add(duplicate_id)
                self.id_changes.append((frame_idx or self.memory.current_frame, track_id, duplicate_id))
                self.current_duplicates[duplicate_id].append(track_id)
            else:
                # Track nuevo o no es parpadeo
                track_remap[track_id] = track_id
                assigned_ids.add(track_id)

        # Paso 2: Aplicar remapeo y actualizar memoria
        corrected_tracks = []
        for track in tracks:
            original_id = track['track_id']
            corrected_id = track_remap[original_id]

            # Copiar track con ID corregido
            corrected_track = track.copy()
            corrected_track['track_id'] = corrected_id
            corrected_tracks.append(corrected_track)

            # Actualizar memoria
            features = None
            if features_dict and original_id in features_dict:
                features = features_dict[original_id]

            self.memory.add_track(corrected_id, track['bbox'],
                                 track.get('class', 2), features,
                                 self.memory.current_frame)

        return corrected_tracks

    def get_statistics(self) -> Dict:
        """Retorna estadísticas de cambios de ID"""
        return {
            'total_id_changes': len(self.id_changes),
            'recent_changes': self.id_changes[-10:] if self.id_changes else [],
            'memory_size': len(self.memory.recent_tracks)
        }

    def reset(self):
        """Reinicia el filtro"""
        self.memory = TrackMemory(self.memory.max_memory, self.memory.flicker_threshold)
        self.current_duplicates.clear()
        self.id_changes.clear()


__all__ = ['AntiFlickerFilter', 'TrackMemory', 'appearance_distance', 'iou']

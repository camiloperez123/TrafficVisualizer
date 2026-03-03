"""
Hybrid Tracking Predictor
Combina Anti-Flicker (precisión) + Motion Predictor (velocidad)
Usa el mejor enfoque según confianza y contexto
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import deque


class HybridTracker:
    """
    Sistema híbrido que usa:
    1. Motion Predictor: rápido, para movimiento consistente
    2. Anti-Flicker: preciso, para casos dudosos
    3. Combina scores de ambos para decisión final
    """

    def __init__(self, anti_flicker_module=None, motion_predictor_module=None,
                 motion_weight: float = 0.6, flicker_weight: float = 0.4):
        """
        Args:
            anti_flicker_module: Instancia de AntiFlickerFilter
            motion_predictor_module: Instancia de MotionPredictor
            motion_weight: Peso de Motion Predictor en score final (0-1)
            flicker_weight: Peso de Anti-Flicker en score final (0-1)

        Ejemplo:
            hybrid = HybridTracker(
                anti_flicker_module=anti_flicker,
                motion_predictor_module=motion_pred,
                motion_weight=0.6,  # 60% confía en movimiento
                flicker_weight=0.4  # 40% confía en buffer
            )
        """
        self.anti_flicker = anti_flicker_module
        self.motion_predictor = motion_predictor_module

        # Pesos de combinación
        motion_weight = np.clip(motion_weight, 0, 1)
        flicker_weight = np.clip(flicker_weight, 0, 1)

        # Normalizar pesos
        total = motion_weight + flicker_weight
        self.motion_weight = motion_weight / total if total > 0 else 0.5
        self.flicker_weight = flicker_weight / total if total > 0 else 0.5

        # Estadísticas
        self.stats = {
            'motion_decisions': 0,
            'flicker_decisions': 0,
            'hybrid_decisions': 0,
            'motion_confidence_avg': 0.0,
            'flicker_confidence_avg': 0.0
        }

    def process_frame(self, detections: List[Dict], frame_idx: int = 0,
                     features_dict: Dict[int, np.ndarray] = None) -> Tuple[List[Dict], Dict]:
        """
        Procesa detecciones usando AMBOS métodos y combina resultados

        Args:
            detections: Lista de detecciones
            frame_idx: Índice del frame
            features_dict: Features visuales (opcional)

        Returns:
            (tracks, analysis) donde analysis contiene info de ambos métodos
        """

        # MÉTODO 1: Motion Predictor (rápido)
        motion_tracks = None
        motion_confidence = 0.0
        motion_analysis = {}

        if self.motion_predictor:
            motion_tracks = self.motion_predictor.process_frame(detections, frame_idx)
            motion_analysis = self._analyze_motion_result(motion_tracks)
            motion_confidence = motion_analysis.get('avg_confidence', 0.0)

        # MÉTODO 2: Anti-Flicker (preciso)
        flicker_tracks = None
        flicker_confidence = 0.0
        flicker_analysis = {}

        if self.anti_flicker:
            flicker_tracks = self.anti_flicker.process_tracks(
                detections,
                frame_idx=frame_idx,
                features_dict=features_dict
            )
            flicker_analysis = self._analyze_flicker_result(flicker_tracks)
            flicker_confidence = flicker_analysis.get('avg_confidence', 0.0)

        # FUSIÓN INTELIGENTE
        if motion_tracks and flicker_tracks:
            final_tracks = self._merge_results(
                motion_tracks,
                flicker_tracks,
                motion_confidence,
                flicker_confidence
            )
            decision_type = 'hybrid'
            self.stats['hybrid_decisions'] += 1

        elif motion_tracks:
            final_tracks = motion_tracks
            decision_type = 'motion_only'
            self.stats['motion_decisions'] += 1

        elif flicker_tracks:
            final_tracks = flicker_tracks
            decision_type = 'flicker_only'
            self.stats['flicker_decisions'] += 1

        else:
            final_tracks = detections
            decision_type = 'none'

        # Actualizar estadísticas
        self.stats['motion_confidence_avg'] = motion_confidence
        self.stats['flicker_confidence_avg'] = flicker_confidence

        analysis = {
            'decision_type': decision_type,
            'motion_confidence': motion_confidence,
            'flicker_confidence': flicker_confidence,
            'motion_analysis': motion_analysis,
            'flicker_analysis': flicker_analysis,
            'combined_confidence': self._weighted_confidence(motion_confidence, flicker_confidence)
        }

        return final_tracks, analysis

    def _analyze_motion_result(self, tracks: List[Dict]) -> Dict:
        """Analiza resultado de Motion Predictor"""
        if not tracks:
            return {'count': 0, 'avg_confidence': 0.0}

        confidences = [t.get('confidence', 1.0) for t in tracks if 'confidence' in t]
        avg_conf = np.mean(confidences) if confidences else 0.8  # Default optimista

        return {
            'count': len(tracks),
            'avg_confidence': avg_conf,
            'moving_objects': sum(1 for t in tracks if t.get('is_moving', False))
        }

    def _analyze_flicker_result(self, tracks: List[Dict]) -> Dict:
        """Analiza resultado de Anti-Flicker"""
        if not tracks:
            return {'count': 0, 'avg_confidence': 0.0}

        confidences = [t.get('score', 0.8) for t in tracks]
        avg_conf = np.mean(confidences) if confidences else 0.7

        return {
            'count': len(tracks),
            'avg_confidence': avg_conf,
            're_associated': len(tracks)  # Anti-flicker siempre re-asocia
        }

    def _merge_results(self, motion_tracks: List[Dict], flicker_tracks: List[Dict],
                      motion_conf: float, flicker_conf: float) -> List[Dict]:
        """
        Fusiona resultados de ambos métodos de forma inteligente

        Estrategia:
        - Si ambos acuerdan en track_id → usar ese ID
        - Si Motion Predictor tiene alta confianza → confiar en él
        - Si Anti-Flicker detecta re-asociación → priorizar
        """

        if not motion_tracks and not flicker_tracks:
            return []

        if not flicker_tracks:
            return motion_tracks

        if not motion_tracks:
            return flicker_tracks

        # Crear mapeo: det_idx → (motion_id, flicker_id)
        motion_by_idx = {i: t.get('track_id') for i, t in enumerate(motion_tracks)}
        flicker_by_idx = {i: t.get('track_id') for i, t in enumerate(flicker_tracks)}

        merged = []

        for det_idx in range(len(motion_tracks)):
            motion_id = motion_by_idx.get(det_idx)
            flicker_id = flicker_by_idx.get(det_idx)

            # Base: usar motion track
            track = motion_tracks[det_idx].copy()

            # Decisión de ID
            if motion_id == flicker_id:
                # ✓ Ambos acuerdan → confianza máxima
                track['confidence'] = 0.95
                track['consensus'] = 'both_agree'

            elif motion_conf > 0.9:
                # Motion Predictor muy seguro → confiar en él
                track['id_source'] = 'motion_high_confidence'
                track['confidence'] = motion_conf

            elif flicker_conf > 0.85:
                # Anti-Flicker muy seguro → considerar su ID
                track['track_id'] = flicker_id
                track['id_source'] = 'flicker_high_confidence'
                track['confidence'] = flicker_conf

            else:
                # Ambos inciertos → usar consenso
                track['track_id'] = flicker_id if flicker_conf > motion_conf else motion_id
                track['id_source'] = 'consensus'
                track['confidence'] = self._weighted_confidence(motion_conf, flicker_conf)

            merged.append(track)

        return merged

    def _weighted_confidence(self, motion_conf: float, flicker_conf: float) -> float:
        """Combina confianzas de ambos métodos"""
        return (motion_conf * self.motion_weight) + (flicker_conf * self.flicker_weight)

    def get_statistics(self) -> Dict:
        """Retorna estadísticas de uso"""
        total = (self.stats['motion_decisions'] +
                self.stats['flicker_decisions'] +
                self.stats['hybrid_decisions'])

        if total == 0:
            return self.stats

        return {
            **self.stats,
            'total_frames': total,
            'hybrid_percentage': (self.stats['hybrid_decisions'] / total * 100),
            'motion_percentage': (self.stats['motion_decisions'] / total * 100),
            'flicker_percentage': (self.stats['flicker_decisions'] / total * 100),
        }


# ============================================================================
# INTEGRATION HELPER - Facilita usar HybridTracker con VehicleDetector
# ============================================================================

def create_hybrid_detector(detector, motion_weight: float = 0.6):
    """
    Factory para crear un detector con HybridTracker

    Uso:
        detector = VehicleDetector(tracker_type='botsort')
        hybrid_detector = create_hybrid_detector(detector, motion_weight=0.6)

        dets = hybrid_detector.detect_vehicles(frame)
        tracks, analysis = hybrid_detector.track_vehicles_hybrid(dets, frame=frame)
    """
    from src.trackers.anti_flicker import AntiFlickerFilter
    from src.trackers.motion_predictor import MotionPredictor

    # Crear ambos módulos
    anti_flicker = AntiFlickerFilter(memory_frames=60, flicker_confidence=0.80)
    motion_predictor = MotionPredictor(memory_frames=20, motion_threshold=0.50)

    # Crear hybrid tracker
    hybrid = HybridTracker(
        anti_flicker_module=anti_flicker,
        motion_predictor_module=motion_predictor,
        motion_weight=motion_weight,
        flicker_weight=1.0 - motion_weight
    )

    # Agregar método al detector
    detector._hybrid_tracker = hybrid

    def track_vehicles_hybrid(detections, frame=None, frame_idx=0, features_dict=None):
        """Versión hybrid de track_vehicles"""
        tracks, analysis = detector._hybrid_tracker.process_frame(
            detections,
            frame_idx=frame_idx,
            features_dict=features_dict
        )
        return tracks, analysis

    detector.track_vehicles_hybrid = track_vehicles_hybrid
    detector.get_hybrid_stats = lambda: hybrid.get_statistics()

    return detector

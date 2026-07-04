"""
BoT-SORT: Robust Associations Multi-Pedestrian Tracking
Combinación de ByteTrack con re-identificación visual para tracking robusto
Evita cambios de ID y duplicaciones mediante matching de apariencia
"""

import numpy as np
from typing import List, Tuple
from scipy.optimize import linear_sum_assignment
from collections import OrderedDict
import cv2


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """Calcula IoU entre dos conjuntos de bboxes"""
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)
    
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    
    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])
    
    iou = wh / (area1 + area2 - wh)
    return iou


def giou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """Calcula GIoU (Generalized IoU) - mejor para oclusiones"""
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)
    
    # IoU
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    
    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])
    union = area1 + area2 - wh
    iou = wh / union
    
    # Área envolvente
    xxc1 = np.minimum(bboxes1[..., 0], bboxes2[..., 0])
    yyc1 = np.minimum(bboxes1[..., 1], bboxes2[..., 1])
    xxc2 = np.maximum(bboxes1[..., 2], bboxes2[..., 2])
    yyc2 = np.maximum(bboxes1[..., 3], bboxes2[..., 3])
    wc = xxc2 - xxc1
    hc = yyc2 - yyc1
    area_enclose = wc * hc
    
    giou = iou - (area_enclose - union) / area_enclose
    return giou


def extract_appearance_features(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """
    Extrae características de apariencia de un bbox
    Usa histograma de color HSV como firma visual simple pero efectiva
    """
    x1, y1, x2, y2 = map(int, bbox[:4])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    
    if x2 <= x1 or y2 <= y1:
        return np.zeros(64)
    
    roi = frame[y1:y2, x1:x2]
    
    # Convertir a HSV para mejor discriminación de color
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # Histograma 3D (H: 16 bins, S: 8 bins, V: 8 bins = 64 features)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], 
                        [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    
    return hist


def cosine_similarity(feat1: np.ndarray, feat2: np.ndarray) -> float:
    """Calcula similitud coseno entre características"""
    if np.linalg.norm(feat1) == 0 or np.linalg.norm(feat2) == 0:
        return 0.0
    return np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2))


class KalmanFilter:
    """Filtro de Kalman para suavizado de trayectorias"""
    
    def __init__(self):
        # Estado: [x, y, w, h, vx, vy, vw, vh]
        self.mean = np.zeros(8)
        self.covariance = np.eye(8)
        
        # Matriz de transición
        dt = 1.0
        self._motion_mat = np.eye(8)
        for i in range(4):
            self._motion_mat[i, i+4] = dt
        
        # Ruido del proceso
        self._std_weight_position = 1./20
        self._std_weight_velocity = 1./160
        
    def predict(self):
        """Predice siguiente estado"""
        std_pos = [
            self._std_weight_position * self.mean[2],
            self._std_weight_position * self.mean[3],
            self._std_weight_position * self.mean[2],
            self._std_weight_position * self.mean[3]
        ]
        std_vel = [
            self._std_weight_velocity * self.mean[2],
            self._std_weight_velocity * self.mean[3],
            self._std_weight_velocity * self.mean[2],
            self._std_weight_velocity * self.mean[3]
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        
        self.mean = np.dot(self._motion_mat, self.mean)
        self.covariance = np.linalg.multi_dot((
            self._motion_mat, self.covariance, self._motion_mat.T)) + motion_cov
        
        return self.mean[:4]
    
    def update(self, bbox):
        """Actualiza con nueva medición"""
        std_pos = [
            self._std_weight_position * self.mean[2],
            self._std_weight_position * self.mean[3],
            self._std_weight_position * self.mean[2],
            self._std_weight_position * self.mean[3]
        ]
        innovation_cov = np.diag(np.square(std_pos))
        
        # Conversión bbox a [cx, cy, w, h]
        x1, y1, x2, y2 = bbox[:4]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        measurement = np.array([cx, cy, w, h])
        
        # Kalman gain: K = P H^T S^-1, con H = [I4 | 0] y S = H P H^T + R.
        # BUG ORIGINAL: usaba self.covariance[:4, :] (filas) en vez de
        # self.covariance[:, :4] (columnas) para P·H^T, lo que producía una
        # matriz de forma incompatible (4,8) vs (4,4) y lanzaba
        # LinAlgError en la primera reasociación exitosa de cualquier track.
        # Como ese error era capturado silenciosamente más arriba, el tracker
        # BoT-SORT nunca lograba mantener un ID más allá del primer frame.
        projected_cov = self.covariance[:4, :4] + innovation_cov
        kalman_gain = np.linalg.lstsq(
            projected_cov.T, self.covariance[:, :4].T, rcond=None)[0].T
        
        # Actualización
        innovation = measurement - self.mean[:4]
        self.mean = self.mean + np.dot(innovation, kalman_gain.T)
        self.covariance = self.covariance - np.linalg.multi_dot((
            kalman_gain, projected_cov, kalman_gain.T))
    
    def get_bbox(self):
        """Convierte estado a bbox [x1, y1, x2, y2]"""
        cx, cy, w, h = self.mean[:4]
        x1 = cx - w/2
        y1 = cy - h/2
        x2 = cx + w/2
        y2 = cy + h/2
        return np.array([x1, y1, x2, y2])
    
    def initialize(self, bbox):
        """Inicializa con bbox"""
        x1, y1, x2, y2 = bbox[:4]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        self.mean[:4] = [cx, cy, w, h]
        self.mean[4:] = 0  # velocidades iniciales = 0


class BotSortTrack:
    """Track individual con re-identificación"""
    
    _count = 0
    
    def __init__(self, bbox: np.ndarray, score: float, cls: int, frame: np.ndarray = None,
                 feat: np.ndarray = None):
        """
        feat: característica de apariencia ya calculada (evita recomputar el histograma).
        Si no se provee, se calcula a partir de `frame` (compatibilidad hacia atrás).
        """
        BotSortTrack._count += 1
        self.track_id = BotSortTrack._count
        self.bbox = bbox
        self.score = score
        self.cls = cls
        self.age = 0
        self.hits = 1
        self.time_since_update = 0
        
        # Kalman filter
        self.kf = KalmanFilter()
        self.kf.initialize(bbox)
        
        # Características de apariencia (galería de últimos frames)
        self.appearance_features = []
        if feat is None and frame is not None:
            feat = extract_appearance_features(frame, bbox)
        if feat is not None:
            self.appearance_features.append(feat)
        self.max_features = 7  # Balance entre memoria y precisión
        
        # Suavizado exponencial de score
        self.smooth_score = score
        self.alpha = 0.25  # Balance de suavizado
    
    def predict(self):
        """Predice siguiente posición"""
        self.age += 1
        self.time_since_update += 1
        self.bbox[:4] = self.kf.predict()
        return self.bbox
    
    def update(self, bbox: np.ndarray, score: float, cls: int, frame: np.ndarray = None,
               feat: np.ndarray = None):
        """Actualiza track con nueva detección.
        feat: característica de apariencia ya calculada (evita recomputar el histograma).
        """
        self.bbox = bbox
        self.cls = cls
        self.hits += 1
        self.time_since_update = 0
        
        # Actualizar Kalman
        self.kf.update(bbox)
        self.bbox[:4] = self.kf.get_bbox()
        
        # Suavizado de score
        self.smooth_score = self.alpha * score + (1 - self.alpha) * self.smooth_score
        self.score = self.smooth_score
        
        # Actualizar características de apariencia (reutiliza la ya calculada en el matching)
        if feat is None and frame is not None:
            feat = extract_appearance_features(frame, bbox)
        if feat is not None:
            self.appearance_features.append(feat)
            if len(self.appearance_features) > self.max_features:
                self.appearance_features.pop(0)
    
    def get_appearance_distance(self, feature: np.ndarray) -> float:
        """
        Calcula distancia de apariencia con la galería
        Retorna: 1 - similitud_promedio (0=idéntico, 1=diferente)
        """
        if len(self.appearance_features) == 0:
            return 1.0
        
        similarities = [cosine_similarity(feat, feature) 
                       for feat in self.appearance_features]
        avg_similarity = np.mean(similarities)
        
        return 1.0 - avg_similarity


class BotSortTracker:
    """
    BoT-SORT Tracker - Tracking robusto con re-identificación
    
    Características:
    - GIoU para mejor matching con oclusiones
    - Re-identificación por apariencia (histograma HSV)
    - Kalman filter para suavizado de trayectorias
    - Matching en cascada: alta confianza + baja confianza + apariencia
    - Buffer de tracks perdidos para recuperación
    """
    
    def __init__(self, iou_threshold: float = 0.6, max_age: int = 30,
                 high_conf: float = 0.6, low_conf: float = 0.1,
                 appearance_weight: float = 0.5, proximity_threshold: float = 0.8):
        """
        Args:
            iou_threshold: Umbral IoU para asociación (más alto = más estricto)
            max_age: Frames máximos sin detección antes de eliminar track
            high_conf: Umbral para detecciones de alta confianza
            low_conf: Umbral para detecciones de baja confianza
            appearance_weight: Peso de apariencia vs IoU (0=solo IoU, 1=solo apariencia)
            proximity_threshold: Umbral de proximidad para matching (GIoU > threshold)
        """
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.appearance_weight = appearance_weight
        self.proximity_threshold = proximity_threshold
        self.tracks = []
        self.frame_count = 0
        
    def update(self, detections: np.ndarray, frame: np.ndarray) -> List[Tuple[int, np.ndarray, float, int]]:
        """
        Actualiza tracker con nuevas detecciones
        
        Args:
            detections: Array Nx6 [x1, y1, x2, y2, score, class]
            frame: Frame actual para extracción de características
            
        Returns:
            Lista de (track_id, bbox, score, class)
        """
        self.frame_count += 1
        
        # Predecir posiciones de tracks existentes
        for track in self.tracks:
            track.predict()
        
        if len(detections) == 0:
            # Sin detecciones, solo eliminar tracks viejos
            self.tracks = [t for t in self.tracks if t.time_since_update < self.max_age]
            return [(t.track_id, t.bbox, t.score, t.cls) for t in self.tracks 
                    if t.hits >= 3 and t.time_since_update < 1]
        
        # Separar detecciones por confianza
        high_detections = detections[detections[:, 4] >= self.high_conf]
        low_detections = detections[(detections[:, 4] >= self.low_conf) & 
                                   (detections[:, 4] < self.high_conf)]
        
        # OPTIMIZACIÓN: calcular la característica de apariencia UNA sola vez por
        # detección (antes se recalculaba por cada par track×detección, es decir
        # N_tracks veces el mismo histograma HSV para la misma detección).
        high_features = [extract_appearance_features(frame, d[:4]) for d in high_detections]
        low_features = [extract_appearance_features(frame, d[:4]) for d in low_detections]
        
        # 1. Asociación de alta confianza (TODOS los tracks vivos, incluidos los
        #    "tentativos" con hits<3 -- antes solo participaban tracks con hits>=3,
        #    lo que impedía que un track recién creado llegara a confirmarse: cada
        #    vehículo generaba un ID nuevo casi cada frame en vez de mantenerse).
        active_tracks = list(self.tracks)
        unmatched_tracks, unmatched_dets = self._associate(
            active_tracks, high_detections, high_features, use_appearance=True)
        
        # 2. Asociación de baja confianza (tracks no matched + low detections)
        remaining_tracks = [active_tracks[i] for i in unmatched_tracks]
        unmatched_tracks2, unmatched_dets2 = self._associate(
            remaining_tracks, low_detections, low_features, use_appearance=True)
        
        # 3. Asociación final por apariencia pura (para recuperar oclusiones)
        final_unmatched_tracks = [remaining_tracks[i] for i in unmatched_tracks2]
        all_unmatched_dets = np.vstack([high_detections[unmatched_dets], 
                                        low_detections[unmatched_dets2]]) if len(unmatched_dets) > 0 and len(unmatched_dets2) > 0 else (
                                       high_detections[unmatched_dets] if len(unmatched_dets) > 0 else 
                                       low_detections[unmatched_dets2] if len(unmatched_dets2) > 0 else np.array([]))
        all_unmatched_feats = ([high_features[i] for i in unmatched_dets] +
                                [low_features[i] for i in unmatched_dets2])
        
        if len(all_unmatched_dets) > 0 and len(final_unmatched_tracks) > 0:
            self._associate_by_appearance(final_unmatched_tracks, all_unmatched_dets,
                                           all_unmatched_feats)
        
        # 4. Inicializar nuevos tracks con detecciones no asociadas
        for det, feat in zip(all_unmatched_dets, all_unmatched_feats):
            # Crear tracks con low_conf para permitir detecciones menos confiables
            if det[4] >= self.low_conf:
                new_track = BotSortTrack(det[:4], det[4], int(det[5]), feat=feat)
                self.tracks.append(new_track)
        
        # Eliminar tracks perdidos
        self.tracks = [t for t in self.tracks if t.time_since_update < self.max_age]
        
        # Retornar tracks activos con balance
        results = []
        for track in self.tracks:
            # Tracks nuevos: solo si están muy activos
            # Tracks confirmados: más tolerancia
            if (track.hits >= 1 and track.time_since_update == 0) or \
               (track.hits >= 3 and track.time_since_update < 2):
                results.append((track.track_id, track.bbox, track.score, track.cls))
        
        return results
    
    def _associate(self, tracks: List[BotSortTrack], detections: np.ndarray,
                  det_features: List[np.ndarray], use_appearance: bool = False) -> Tuple[List[int], List[int]]:
        """
        Asocia tracks con detecciones usando GIoU + apariencia opcional
        
        Args:
            det_features: características de apariencia ya calculadas (una por detección,
                          en el mismo orden que `detections`). Evita recomputar el
                          histograma HSV una vez por cada combinación track×detección.
        
        Returns:
            (índices_tracks_no_matched, índices_detections_no_matched)
        """
        if len(tracks) == 0 or len(detections) == 0:
            return list(range(len(tracks))), list(range(len(detections)))
        
        # Matriz de costos combinada
        track_bboxes = np.array([t.bbox[:4] for t in tracks])
        det_bboxes = detections[:, :4]
        
        # GIoU (más bajo = mejor)
        giou_matrix = giou_batch(track_bboxes, det_bboxes)
        giou_cost = 1 - giou_matrix  # Convertir a costo
        
        # Apariencia (si está habilitada) - reutiliza las features precalculadas
        if use_appearance and self.appearance_weight > 0:
            appearance_cost = np.zeros_like(giou_cost)
            for i, track in enumerate(tracks):
                for j, feat in enumerate(det_features):
                    appearance_cost[i, j] = track.get_appearance_distance(feat)
            
            # Combinar costos
            combined_cost = (1 - self.appearance_weight) * giou_cost + \
                          self.appearance_weight * appearance_cost
        else:
            combined_cost = giou_cost
        
        # Hungarian algorithm
        row_indices, col_indices = linear_sum_assignment(combined_cost)
        
        # Filtrar matches con criterio balanceado
        matches = []
        unmatched_tracks = list(range(len(tracks)))
        unmatched_dets = list(range(len(detections)))
        
        for row, col in zip(row_indices, col_indices):
            # Aceptar si: GIoU razonable O (GIoU aceptable Y apariencia buena)
            giou_ok = giou_matrix[row, col] >= self.proximity_threshold
            appearance_ok = not use_appearance or combined_cost[row, col] < 0.7
            
            if giou_ok or (giou_matrix[row, col] >= -0.3 and appearance_ok):
                tracks[row].update(detections[col, :4], detections[col, 4],
                                 int(detections[col, 5]), feat=det_features[col])
                matches.append((row, col))
                unmatched_tracks.remove(row)
                unmatched_dets.remove(col)
        
        return unmatched_tracks, unmatched_dets
    
    def _associate_by_appearance(self, tracks: List[BotSortTrack],
                                detections: np.ndarray, det_features: List[np.ndarray]):
        """Asociación final solo por apariencia (recuperación de oclusiones).
        det_features: características ya calculadas, alineadas con `detections`."""
        if len(tracks) == 0 or len(detections) == 0:
            return
        
        # Matriz de distancias de apariencia (reutiliza features precalculadas)
        appearance_cost = np.zeros((len(tracks), len(detections)))
        for i, track in enumerate(tracks):
            for j, feat in enumerate(det_features):
                appearance_cost[i, j] = track.get_appearance_distance(feat)
        
        # Hungarian
        row_indices, col_indices = linear_sum_assignment(appearance_cost)
        
        # Umbral de apariencia más estricto para evitar matches incorrectos
        appearance_threshold = 0.4  # Solo si son muy similares (60%+ similitud)
        for row, col in zip(row_indices, col_indices):
            if appearance_cost[row, col] < appearance_threshold:
                tracks[row].update(detections[col, :4], detections[col, 4],
                                 int(detections[col, 5]), feat=det_features[col])
    
    def reset(self):
        """Reinicia el tracker"""
        self.tracks = []
        self.frame_count = 0
        BotSortTrack._count = 0

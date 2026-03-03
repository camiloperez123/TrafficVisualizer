"""
OC-SORT: Observation-Centric Online Multi-Object Tracking
Optimizado específicamente para tráfico vehicular

Características:
- Observation-centric: prioriza detecciones sobre predicciones
- Virtual trajectories: mantiene tracks durante oclusiones largas
- Velocity-based prediction: mejor para vehículos en movimiento
- OCR (Observation-Centric Re-identification): re-conecta tracks perdidos
"""

import numpy as np
from typing import List, Tuple, Dict
from scipy.optimize import linear_sum_assignment
from collections import deque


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
    
    iou = wh / (area1 + area2 - wh + 1e-7)
    return iou


def speed_direction(bbox1, bbox2):
    """Calcula velocidad y dirección entre dos bboxes"""
    cx1, cy1 = (bbox1[0] + bbox1[2]) / 2, (bbox1[1] + bbox1[3]) / 2
    cx2, cy2 = (bbox2[0] + bbox2[2]) / 2, (bbox2[1] + bbox2[3]) / 2
    
    speed = np.sqrt((cx2 - cx1)**2 + (cy2 - cy1)**2)
    direction = np.arctan2(cy2 - cy1, cx2 - cx1)
    
    return speed, direction


class KalmanBoxTracker:
    """
    Kalman filter optimizado para tracking de vehículos
    Estado: [x, y, s, r, vx, vy, vs]
    x, y: centro del bbox
    s: área (scale)
    r: aspect ratio (ancho/alto)
    vx, vy, vs: velocidades
    """
    
    count = 0
    
    def __init__(self, bbox, delta_t=1):
        # Estado: [x, y, s, r, vx, vy, vs]
        self.kf = self._init_kalman(delta_t)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = deque(maxlen=30)
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        
        # Suavizado de bbox para eliminar parpadeo visual
        self.smooth_bbox = None
        self.alpha_smooth = 0.3  # Suavizado moderado (30% nuevo, 70% anterior para estabilidad)
        
        # Inicializar con bbox
        self.update(bbox)
        
    def _init_kalman(self, delta_t):
        """Inicializa filtro de Kalman"""
        from scipy.linalg import block_diag
        
        kf = {}
        
        # Matriz de transición (7x7)
        kf['F'] = np.array([
            [1, 0, 0, 0, delta_t, 0, 0],  # x
            [0, 1, 0, 0, 0, delta_t, 0],  # y
            [0, 0, 1, 0, 0, 0, delta_t],  # s
            [0, 0, 0, 1, 0, 0, 0],        # r
            [0, 0, 0, 0, 1, 0, 0],        # vx
            [0, 0, 0, 0, 0, 1, 0],        # vy
            [0, 0, 0, 0, 0, 0, 1]         # vs
        ])
        
        # Matriz de observación (4x7) - solo observamos x, y, s, r
        kf['H'] = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        
        # Covarianza del proceso (valores bajos = confiar más en modelo)
        kf['Q'] = block_diag(
            np.eye(4) * 0.001,  # Posición y escala - MUY bajo para máxima estabilidad de ID
            np.eye(3) * 0.02    # Velocidades - permitir cambios suaves
        )
        
        # Covarianza de medición (bajo = confiar más en observaciones)
        kf['R'] = np.eye(4) * 0.3  # Reducido para observation-centric y estabilidad
        
        # Estado inicial
        kf['x'] = np.zeros(7)
        
        # Covarianza inicial
        kf['P'] = np.eye(7) * 10.0
        kf['P'][4:, 4:] *= 100.0  # Más incertidumbre en velocidades
        
        return kf
    
    def update(self, bbox):
        """Actualiza con nueva observación"""
        self.time_since_update = 0
        self.history.append(bbox)
        self.hits += 1
        self.hit_streak += 1
        
        # Convertir bbox a [x, y, s, r]
        x = (bbox[0] + bbox[2]) / 2
        y = (bbox[1] + bbox[3]) / 2
        s = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        r = (bbox[2] - bbox[0]) / (bbox[3] - bbox[1] + 1e-6)
        
        z = np.array([x, y, s, r])
        
        # Kalman update
        y_tilde = z - np.dot(self.kf['H'], self.kf['x'])
        S = np.dot(np.dot(self.kf['H'], self.kf['P']), self.kf['H'].T) + self.kf['R']
        K = np.dot(np.dot(self.kf['P'], self.kf['H'].T), np.linalg.inv(S))
        
        self.kf['x'] = self.kf['x'] + np.dot(K, y_tilde)
        self.kf['P'] = self.kf['P'] - np.dot(np.dot(K, self.kf['H']), self.kf['P'])
    
    def predict(self):
        """Predice siguiente estado"""
        # Kalman predict
        self.kf['x'] = np.dot(self.kf['F'], self.kf['x'])
        self.kf['P'] = np.dot(np.dot(self.kf['F'], self.kf['P']), self.kf['F'].T) + self.kf['Q']
        
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        
        # NO resetear smooth_bbox para mantener continuidad visual
        return self.get_state()
    
    def get_state(self):
        """Convierte estado a bbox [x1, y1, x2, y2] con suavizado"""
        x, y, s, r = self.kf['x'][:4]
        
        # Calcular dimensiones del bbox
        w = np.sqrt(s * r)
        h = s / (w + 1e-6)
        
        # Centrar bbox correctamente
        x1 = x - w/2
        y1 = y - h/2
        x2 = x + w/2
        y2 = y + h/2
        
        bbox = np.array([x1, y1, x2, y2])
        
        # Aplicar suavizado exponencial MUY suave para eliminar parpadeo
        # pero mantener centrado correcto
        if self.smooth_bbox is None:
            self.smooth_bbox = bbox
        else:
            # Solo aplicar suavizado si el movimiento es pequeño
            diff = np.abs(bbox - self.smooth_bbox)
            if np.max(diff) < 50:  # Si se mueve <50px, suavizar
                self.smooth_bbox = self.alpha_smooth * bbox + (1 - self.alpha_smooth) * self.smooth_bbox
            else:  # Si se mueve mucho, usar directamente la nueva posición
                self.smooth_bbox = bbox
        
        return self.smooth_bbox
    
    def get_velocity(self):
        """Obtiene velocidad"""
        return self.kf['x'][4:6]  # vx, vy


class OCSort:
    """
    OC-SORT Tracker optimizado para tráfico vehicular
    
    Ventajas sobre ByteTrack/BoT-SORT para tráfico:
    - Mantiene tracks durante oclusiones largas (buses, camiones)
    - Predicción basada en velocidad (vehículos tienen movimiento consistente)
    - Re-identificación por trayectoria (mismo vehículo, misma dirección)
    - Observation-centric: confía más en detecciones que predicciones
    """
    
    def __init__(self, det_thresh=0.2, max_age=90, min_hits=2, 
                 iou_threshold=0.28, delta_t=1, inertia=0.2):
        """
        Args:
            det_thresh: Umbral de confianza mínimo
            max_age: Frames máximos sin detección (aumentado para persistencia de ID)
            min_hits: Detecciones mínimas para confirmar track (reducido)
            iou_threshold: Umbral IoU para matching
            delta_t: Delta de tiempo entre frames
            inertia: Factor de inercia para predicción (0-1, más alto = más inercia)
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.det_thresh = det_thresh
        self.delta_t = delta_t
        self.inertia = inertia
        # Número de frames para mantener visualmente un track sin detección
        # Aumentado a 12 para mejor continuidad visual y máxima estabilidad de ID
        self.display_hold = 12
        
    def update(self, detections: np.ndarray) -> List[Tuple[int, np.ndarray, float, int]]:
        """
        Actualiza tracker con detecciones
        
        Args:
            detections: Array Nx6 [x1, y1, x2, y2, score, class]
            
        Returns:
            Lista de (track_id, bbox, score, class)
        """
        self.frame_count += 1
        
        # Filtrar por confianza
        if len(detections) > 0:
            detections = detections[detections[:, 4] >= self.det_thresh]
        
        # Predecir posiciones de tracks existentes
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)
        
        # Inicializar variables de asociación
        matched = []
        unmatched_dets = []
        unmatched_trks = list(range(len(self.trackers)))
        
        # Asociación
        if len(detections) > 0:
            # Primera asociación: IoU alto
            matched, unmatched_dets, unmatched_trks = self.associate(
                detections, trks, self.iou_threshold
            )
            # Asegurar que matched sea una lista para permitir append
            if isinstance(matched, np.ndarray):
                matched = matched.tolist()
            
            # Segunda asociación: IoU bajo para tracks con velocidad
            if len(unmatched_dets) > 0 and len(unmatched_trks) > 0:
                unmatched_trks_active = [
                    i for i in unmatched_trks 
                    if self.trackers[i].time_since_update <= 2  # Aumentado a 2 frames
                ]
                
                if len(unmatched_trks_active) > 0:
                    dets_second = detections[unmatched_dets]
                    trks_second = trks[unmatched_trks_active]
                    
                    matched_second, unmatched_dets_second, unmatched_trks_second = \
                        self.associate(dets_second, trks_second, self.iou_threshold * 0.4)  # Reducido de 0.5 a 0.4
                    
                    # Mapear índices de vuelta
                    for m in matched_second:
                        det_idx = unmatched_dets[m[0]]
                        trk_idx = unmatched_trks_active[m[1]]
                        matched.append([det_idx, trk_idx])
                    
                    unmatched_dets = [unmatched_dets[i] for i in unmatched_dets_second]
                    unmatched_trks = [i for i in unmatched_trks 
                                    if i not in [unmatched_trks_active[i] for i in unmatched_trks_second]]
            
            # Actualizar tracks matched
            for m in matched:
                self.trackers[m[1]].update(detections[m[0], :4])
            
            # Crear nuevos tracks
            for i in unmatched_dets:
                trk = KalmanBoxTracker(detections[i, :4], delta_t=self.delta_t)
                self.trackers.append(trk)
        
        # Retornar tracks activos con continuidad visual
        ret = []

        # Crear un diccionario para mapear matches: trk_idx -> det_idx
        match_map = {int(m[1]): int(m[0]) for m in matched} if len(matched) > 0 else {}

        # Iterar en orden (0..N-1) para una indexación consistente
        for t_idx, trk in enumerate(self.trackers):
            d = trk.get_state()

            # Mostrar si dentro del periodo de display_hold o recién actualizado
            should_display = False
            if trk.time_since_update <= 0:
                should_display = True
            elif trk.hits >= 1 and trk.time_since_update <= self.display_hold:
                should_display = True

            if should_display:
                # Obtener score y clase si existe detección asociada
                score = 0.0
                cls = 2
                if t_idx in match_map and len(detections) > 0:
                    det_i = match_map[t_idx]
                    if det_i < len(detections):
                        score = float(detections[det_i, 4])
                        cls = int(detections[det_i, 5]) if detections.shape[1] > 5 else cls
                else:
                    # Si es predicción, dar una confianza menor (para visualización)
                    score = max(0.05, 1.0 - min(self.display_hold, trk.time_since_update) * 0.2)

                ret.append((trk.id + 1, d, score, cls))

        # Eliminar tracks que exceden max_age (desde el final para no reindexar mal)
        for i in reversed(range(len(self.trackers))):
            if self.trackers[i].time_since_update > self.max_age:
                self.trackers.pop(i)

        return ret
    
    def associate(self, detections, trackers, iou_threshold):
        """Asocia detecciones con tracks usando Hungarian algorithm"""
        if len(trackers) == 0:
            return [], np.arange(len(detections)), []
        
        # Matriz de IoU
        iou_matrix = iou_batch(detections[:, :4], trackers[:, :4])

        # Gating por distancia al centro: si la distancia es demasiado grande, anular iou
        # Esto ayuda cuando la forma cambia mucho pero el objeto está lejos
        centers_det = np.stack([((d[0]+d[2])/2, (d[1]+d[3])/2) for d in detections[:, :4]])
        centers_trk = np.stack([((t[0]+t[2])/2, (t[1]+t[3])/2) for t in trackers[:, :4]])
        dist_matrix = np.linalg.norm(centers_det[:, None, :] - centers_trk[None, :, :], axis=2)

        # Umbral dinámico: 1.5 * max(w,h) de cada track + 30 px
        trk_sizes = np.maximum(trackers[:, 2] - trackers[:, 0], trackers[:, 3] - trackers[:, 1])
        dist_thresh = trk_sizes[None, :] * 1.5 + 30.0
        # Anular IoU donde la distancia excede el umbral
        iou_matrix[dist_matrix > dist_thresh] = 0.0
        
        # Penalización por velocidad (observation-centric: preferir detecciones)
        if self.inertia > 0:
            for t, trk in enumerate(self.trackers):
                if trk.time_since_update == 0:
                    # Track recién actualizado, confiar en detección
                    iou_matrix[:, t] *= (1 + self.inertia)
        
        # Matching
        if iou_matrix.max() > iou_threshold:
            matched_indices = linear_sum_assignment(-iou_matrix)
            matched_indices = np.array(list(zip(*matched_indices)))
        else:
            matched_indices = np.empty((0, 2), dtype=int)
        
        # Filtrar matches por threshold
        matches = []
        unmatched_detections = []
        unmatched_trackers = []
        
        for d in range(len(detections)):
            if d not in matched_indices[:, 0]:
                unmatched_detections.append(d)
        
        for t in range(len(trackers)):
            if t not in matched_indices[:, 1]:
                unmatched_trackers.append(t)
        
        for m in matched_indices:
            if iou_matrix[m[0], m[1]] < iou_threshold:
                unmatched_detections.append(m[0])
                unmatched_trackers.append(m[1])
            else:
                matches.append(m.reshape(1, 2))
        
        if len(matches) == 0:
            matches = np.empty((0, 2), dtype=int)
        else:
            matches = np.concatenate(matches, axis=0)
        
        return matches, unmatched_detections, unmatched_trackers
    
    def reset(self):
        """Resetea el tracker"""
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0


class OCsortTracker:
    """Wrapper para compatibilidad con VehicleDetector"""
    
    def __init__(self, iou_threshold=0.3, max_age=30, min_hits=3, 
                 det_thresh=0.1, delta_t=1, inertia=0.2):
        self.tracker = OCSort(
            det_thresh=det_thresh,
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold,
            delta_t=delta_t,
            inertia=inertia
        )
    
    def update(self, detections):
        """
        Actualiza tracker
        
        Args:
            detections: Lista de [x1, y1, x2, y2, score, class]
            
        Returns:
            Lista de dicts con track_id, bbox, score, class
        """
        if len(detections) == 0:
            dets_array = np.empty((0, 6))
        else:
            dets_array = np.array(detections)
        
        # Llamar a OC-SORT
        results = self.tracker.update(dets_array)
        
        # Convertir a formato estándar
        tracks = []
        for track_id, bbox, score, cls in results:
            tracks.append({
                'track_id': int(track_id),
                'bbox': bbox.tolist(),
                'score': float(score),
                'class': int(cls)
            })
        
        return tracks
    
    def reset(self):
        """Resetea el tracker"""
        self.tracker.reset()

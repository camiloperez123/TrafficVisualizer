"""
Módulo para la gestión de Checkpoints (Líneas de conteo)
"""

class CheckpointLine:
    """Representa una línea de checkpoint para registrar cruces únicos"""

    def __init__(self, name, p1, p2, color=(255, 0, 0)):
        self.name = name
        self.p1 = p1  # (x1, y1)
        self.p2 = p2  # (x2, y2)
        self.color = color
        self.crossing_history = []  # Historial acumulativo: [{frame, track_id, direction}] - único e irrepetible
        self.crossing_ids = set()  # Set para verificar eventos únicos (frame, track_id)
        self.crossings = {}  # Diccionario de cruces activos en la sesión actual

    def check_crossing(self, track_id, prev_pos, curr_pos, frame_idx):
        """Verifica si el centro del vehículo cruzó la línea del checkpoint"""
        if prev_pos is None or curr_pos is None:
            return None

        # Verificar si el centro cruzó la línea (cualquier ángulo, excepto paralelo)
        crossed, intersection_point = self.check_line_crossing(prev_pos, curr_pos)

        if crossed:
            # Crear ID único para este evento (frame + track_id)
            event_id = (frame_idx, track_id)

            # Si ya fue registrado en este frame, no repetir
            if event_id in self.crossing_ids:
                return None

            # Determinar dirección basándose en el vector de movimiento perpendicular
            direction = self.get_crossing_direction(prev_pos, curr_pos)

            # Registrar en historial acumulativo (único e irrepetible)
            crossing_data = {
                'frame': frame_idx,
                'track_id': track_id,
                'direction': direction,
                'position': intersection_point
            }
            self.crossing_history.append(crossing_data)
            self.crossing_ids.add(event_id)

            # Actualizar diccionario de cruces (para compatibilidad con lógica de app)
            self.crossings[track_id] = crossing_data

            return direction

        return None

    def check_line_crossing(self, prev_center, curr_center):
        """
        Verifica si el centro del vehículo cruzó la línea del checkpoint.
        Retorna (crossed: bool, intersection_point: tuple)
        """
        x1, y1 = float(self.p1[0]), float(self.p1[1])
        x2, y2 = float(self.p2[0]), float(self.p2[1])

        x3, y3 = float(prev_center[0]), float(prev_center[1])
        x4, y4 = float(curr_center[0]), float(curr_center[1])

        # Vectores
        r_x, r_y = x2 - x1, y2 - y1
        s_x, s_y = x4 - x3, y4 - y3

        # Determinante (r x s)
        denom = r_x * s_y - r_y * s_x

        eps = 1e-9
        if abs(denom) < eps:
            return False, None

        # Vector from p1 to p3
        px, py = x3 - x1, y3 - y1

        numerator_r = px * s_y - py * s_x
        numerator_s = px * r_y - py * r_x

        r = numerator_r / denom
        s = numerator_s / denom

        if -eps <= r <= 1 + eps and -eps <= s <= 1 + eps:
            ix = x1 + r * r_x
            iy = y1 + r * r_y
            return True, (float(ix), float(iy))

        return False, None

    def get_crossing_direction(self, prev_pos, curr_pos):
        """Determina la dirección del cruce"""
        # Producto cruzado para determinar lado
        val = (self.p2[0] - self.p1[0]) * (prev_pos[1] - self.p1[1]) - (self.p2[1] - self.p1[1]) * (prev_pos[0] - self.p1[0])
        return 'entrada' if val > 0 else 'salida'

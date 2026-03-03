#!/usr/bin/env python3
"""
INTEGRACIÓN GUI <-> SERVIDOR REMOTO
Módulo para integrar el procesamiento remoto con la GUI existente
"""

import sys
from pathlib import Path

# Agregar cliente al path
sys.path.insert(0, str(Path(__file__).parent.parent))

from client.remote_processor_client import RemoteVideoProcessor


class RemoteProcessingAdapter:
    """
    Adaptador que permite a la GUI usar procesamiento remoto
    manteniendo la misma interfaz que el detector local
    """
    
    def __init__(self, server_url: str, app_instance):
        """
        Args:
            server_url: URL del servidor (ej: http://192.168.1.100:5000)
            app_instance: Instancia de TrafficAnalyzerApp
        """
        self.client = RemoteVideoProcessor(server_url)
        self.app = app_instance
        self.detections_buffer = []
        
    def check_connection(self) -> bool:
        """Verifica conexión con el servidor"""
        return self.client.check_server()
    
    def process_video_remote(self):
        """
        Procesa el video usando el servidor remoto
        Mantiene toda la funcionalidad de checkpoints y tabla
        """
        if not self.app.video_path:
            return
        
        # Configurar callbacks
        self.client.set_callbacks(
            on_progress=self._on_progress,
            on_detection=self._on_detection,
            on_complete=self._on_complete
        )
        
        # Obtener configuración de la GUI
        config = {
            'tracker': self.app.tracker_var.get(),
            'conf_threshold': self.app.conf_var.get(),
            'speed_multiplier': self.app.speed_var.get()
        }
        
        # Subir video
        print(f"\n{'='*70}")
        print("📡 PROCESAMIENTO REMOTO")
        print(f"{'='*70}")
        print(f"Servidor: {self.client.server_url}")
        print(f"Video: {Path(self.app.video_path).name}")
        
        session_id = self.client.upload_video(self.app.video_path, config)
        if not session_id:
            print("❌ Error subiendo video")
            return
        
        # Iniciar procesamiento
        if self.client.start_processing(config):
            self.app.processing = True
            self.app.process_btn.configure(state="disabled", text="🌐 Procesando en servidor...")
            
            # Monitorear progreso en thread separado
            import threading
            threading.Thread(target=self._monitor_progress, daemon=True).start()
    
    def _monitor_progress(self):
        """Monitorea el progreso del procesamiento remoto"""
        import time
        
        while self.client.processing:
            status = self.client.get_status()
            if status:
                # Actualizar progreso en GUI
                if hasattr(self.app, 'update_processing_progress'):
                    self.app.update_processing_progress(
                        status['current_frame'],
                        status['total_frames']
                    )
            time.sleep(1)
    
    def _on_progress(self, status):
        """Callback cuando hay actualización de progreso"""
        progress = status.get('progress', 0)
        current = status.get('current_frame', 0)
        total = status.get('total_frames', 0)
        
        print(f"📊 Progreso: {progress:.1f}% ({current:,}/{total:,} frames)")
    
    def _on_detection(self, frame, detections):
        """
        Callback cuando llegan nuevas detecciones
        Aquí es donde aplicamos los checkpoints de la GUI
        """
        # Guardar detecciones
        self.detections_buffer.extend(detections)
        
        # Aplicar lógica de checkpoints si existen
        if hasattr(self.app, 'checkpoints') and self.app.checkpoints:
            for detection in detections:
                track_id = detection['track_id']
                center = detection['center']
                
                # Verificar cruce de checkpoints
                for checkpoint in self.app.checkpoints:
                    if self._check_checkpoint_crossing(track_id, center, checkpoint):
                        # Registrar cruce
                        direction = self._get_crossing_direction(center, checkpoint)
                        
                        if track_id not in self.app.vehicle_journeys:
                            self.app.vehicle_journeys[track_id] = []
                        
                        self.app.vehicle_journeys[track_id].append({
                            'checkpoint': checkpoint.name,
                            'direction': direction,
                            'frame': frame,
                            'timestamp': frame / self.app.video_player.fps
                        })
        
        # Actualizar tabla Excel-like en tiempo real
        if hasattr(self.app, 'update_tracking_table'):
            # Convertir detecciones al formato esperado
            tracks_data = {}
            for det in detections:
                track_id = det['track_id']
                if track_id not in tracks_data:
                    tracks_data[track_id] = {
                        'id': track_id,
                        'class': det['class'],
                        'bbox': det['bbox'],
                        'conf': det['confidence']
                    }
            
            self.app.update_tracking_table(frame, tracks_data, {})
        
        # Escribir CSV en tiempo real
        if hasattr(self.app, 'realtime_csv_writer') and self.app.realtime_csv_writer:
            for det in detections:
                self.app.realtime_csv_writer.write_detection(
                    frame=frame,
                    track_id=det['track_id'],
                    class_name=det['class'],
                    bbox=det['bbox'],
                    confidence=det['confidence']
                )
    
    def _on_complete(self, summary):
        """Callback cuando el procesamiento termina"""
        print(f"\n{'='*70}")
        print("✅ PROCESAMIENTO REMOTO COMPLETADO")
        print(f"{'='*70}")
        print(f"Total detecciones: {summary.get('total_detections', 0):,}")
        
        # Obtener resultados completos
        results = self.client.get_all_results()
        if results:
            # Generar Excel con todas las detecciones
            if hasattr(self.app, 'export_to_excel'):
                self.app.export_to_excel(results['detections'])
        
        # Restaurar GUI
        self.app.processing = False
        self.app.process_btn.configure(state="normal", text="▶ Procesar Video Completo")
    
    def _check_checkpoint_crossing(self, track_id, center, checkpoint):
        """Verifica si un vehículo cruzó un checkpoint"""
        # Lógica de cruce de línea (igual que en VehicleDetector)
        if track_id not in self.app.previous_positions:
            self.app.previous_positions[track_id] = center
            return False
        
        prev_pos = self.app.previous_positions[track_id]
        curr_pos = center
        
        # Verificar intersección con la línea del checkpoint
        crossed = self._line_intersection(
            prev_pos, curr_pos,
            checkpoint.p1, checkpoint.p2
        )
        
        self.app.previous_positions[track_id] = center
        
        return crossed
    
    def _line_intersection(self, p1, p2, p3, p4):
        """Verifica si dos líneas se intersectan"""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4
        
        denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(denom) < 1e-10:
            return False
        
        t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
        u = -((x1-x2)*(y1-y3) - (y1-y2)*(x1-x3)) / denom
        
        return 0 < t < 1 and 0 < u < 1
    
    def _get_crossing_direction(self, center, checkpoint):
        """Determina la dirección del cruce (entrada/salida)"""
        # Producto cruzado para determinar lado
        x, y = center
        x1, y1 = checkpoint.p1
        x2, y2 = checkpoint.p2
        
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        
        return 'in' if cross > 0 else 'out'


# ============================================================================
# MODIFICACIONES SUGERIDAS PARA app.py
# ============================================================================

"""
Para integrar en tu GUI existente, agregar estas modificaciones en src/app.py:

1. En __init__ de TrafficAnalyzerApp:

    # Añadir después de las variables existentes
    self.remote_mode = False  # False = local, True = remoto
    self.remote_adapter = None
    self.server_url_var = ctk.StringVar(value="http://localhost:5000")

2. En create_sidebar, agregar sección de servidor remoto:

    # Servidor Remoto
    server_section = ctk.CTkLabel(sidebar, text="🌐 Servidor Remoto (Opcional)", 
                                  font=ctk.CTkFont(size=14, weight="bold"))
    server_section.grid(row=20, column=0, padx=20, pady=(15, 5), sticky="w")
    
    # Checkbox para activar modo remoto
    self.remote_checkbox = ctk.CTkCheckBox(
        sidebar, 
        text="Usar servidor remoto con GPU",
        variable=ctk.BooleanVar(value=False),
        command=self.toggle_remote_mode
    )
    self.remote_checkbox.grid(row=21, column=0, padx=20, pady=5, sticky="w")
    
    # URL del servidor
    server_url_label = ctk.CTkLabel(sidebar, text="URL del servidor:")
    server_url_label.grid(row=22, column=0, padx=20, pady=(5, 2), sticky="w")
    
    self.server_url_entry = ctk.CTkEntry(sidebar, textvariable=self.server_url_var, width=340)
    self.server_url_entry.grid(row=23, column=0, padx=20, pady=(0, 5))
    
    # Botón de test conexión
    self.test_connection_btn = ctk.CTkButton(
        sidebar,
        text="🔌 Probar Conexión",
        command=self.test_remote_connection,
        width=340,
        state="disabled"
    )
    self.test_connection_btn.grid(row=24, column=0, padx=20, pady=(0, 10))

3. Agregar métodos:

    def toggle_remote_mode(self):
        self.remote_mode = self.remote_checkbox.get()
        state = "normal" if self.remote_mode else "disabled"
        self.server_url_entry.configure(state=state)
        self.test_connection_btn.configure(state=state)
    
    def test_remote_connection(self):
        from client.remote_processing_adapter import RemoteProcessingAdapter
        
        server_url = self.server_url_var.get()
        adapter = RemoteProcessingAdapter(server_url, self)
        
        if adapter.check_connection():
            messagebox.showinfo("Éxito", "✅ Conexión exitosa con el servidor")
            self.remote_adapter = adapter
        else:
            messagebox.showerror("Error", "❌ No se pudo conectar al servidor")
    
    def start_processing(self):
        # Al inicio del método existente, agregar:
        
        if self.remote_mode and self.remote_adapter:
            # Usar procesamiento remoto
            self.remote_adapter.process_video_remote()
            return
        
        # ... resto del código existente para procesamiento local ...

"""

print(__doc__)

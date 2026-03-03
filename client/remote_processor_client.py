#!/usr/bin/env python3
"""
CLIENTE DE PROCESAMIENTO REMOTO
Se integra con la GUI existente para enviar videos al servidor y recibir resultados
"""

import requests
import json
import time
import threading
from pathlib import Path
from typing import Callable, Optional
import sseclient  # pip install sseclient-py


class RemoteVideoProcessor:
    """Cliente para comunicarse con el servidor de procesamiento"""
    
    def __init__(self, server_url: str = "http://localhost:5000"):
        self.server_url = server_url.rstrip('/')
        self.session_id = None
        self.processing = False
        self.on_progress_callback = None
        self.on_detection_callback = None
        self.on_complete_callback = None
        
    def check_server(self) -> bool:
        """Verifica que el servidor esté disponible"""
        try:
            response = requests.get(f"{self.server_url}/api/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Servidor conectado")
                print(f"   GPU: {data.get('gpu_name', 'No disponible')}")
                return True
        except Exception as e:
            print(f"❌ Error conectando al servidor: {e}")
        return False
    
    def upload_video(self, video_path: str, config: dict = None) -> Optional[str]:
        """
        Sube el video al servidor
        
        Args:
            video_path: Ruta local del video
            config: Configuración (tracker, conf_threshold, etc)
            
        Returns:
            session_id si fue exitoso, None si hubo error
        """
        try:
            print(f"📤 Subiendo video al servidor...")
            
            files = {'video': open(video_path, 'rb')}
            data = {'config': json.dumps(config or {})}
            
            response = requests.post(
                f"{self.server_url}/api/upload",
                files=files,
                data=data,
                timeout=300  # 5 minutos para upload
            )
            
            if response.status_code == 200:
                result = response.json()
                self.session_id = result['session_id']
                print(f"✅ Video subido: {result['filename']}")
                print(f"   Session ID: {self.session_id}")
                return self.session_id
            else:
                print(f"❌ Error subiendo video: {response.text}")
                return None
                
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    def start_processing(self, config: dict = None) -> bool:
        """
        Inicia el procesamiento del video en el servidor
        
        Args:
            config: Configuración adicional
            
        Returns:
            True si se inició correctamente
        """
        if not self.session_id:
            print("❌ No hay sesión activa. Sube un video primero.")
            return False
        
        try:
            print(f"🚀 Iniciando procesamiento remoto...")
            
            response = requests.post(
                f"{self.server_url}/api/process/{self.session_id}",
                json=config or {},
                timeout=10
            )
            
            if response.status_code == 200:
                self.processing = True
                print(f"✅ Procesamiento iniciado")
                
                # Iniciar thread para recibir resultados
                thread = threading.Thread(target=self._stream_results, daemon=True)
                thread.start()
                
                return True
            else:
                print(f"❌ Error iniciando procesamiento: {response.text}")
                return False
                
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def _stream_results(self):
        """Recibe resultados en tiempo real vía Server-Sent Events"""
        try:
            url = f"{self.server_url}/api/stream/{self.session_id}"
            response = requests.get(url, stream=True, timeout=None)
            client = sseclient.SSEClient(response)
            
            for event in client.events():
                if event.data:
                    try:
                        data = json.loads(event.data)
                        
                        if data.get('type') == 'detections':
                            # Callback con detecciones
                            if self.on_detection_callback:
                                self.on_detection_callback(data['frame'], data['data'])
                        
                        elif data.get('type') == 'completed':
                            # Procesamiento completado
                            self.processing = False
                            if self.on_complete_callback:
                                self.on_complete_callback(data)
                            break
                        
                        elif data.get('type') == 'heartbeat':
                            # Solo mantiene la conexión viva
                            pass
                            
                    except json.JSONDecodeError:
                        pass
                        
        except Exception as e:
            print(f"❌ Error en stream: {e}")
            self.processing = False
    
    def get_status(self) -> Optional[dict]:
        """Obtiene el estado actual del procesamiento"""
        if not self.session_id:
            return None
        
        try:
            response = requests.get(
                f"{self.server_url}/api/status/{self.session_id}",
                timeout=5
            )
            
            if response.status_code == 200:
                status = response.json()
                
                # Callback de progreso
                if self.on_progress_callback:
                    self.on_progress_callback(status)
                
                return status
            
        except Exception as e:
            print(f"❌ Error obteniendo estado: {e}")
        
        return None
    
    def get_all_results(self) -> Optional[dict]:
        """Obtiene todos los resultados al finalizar"""
        if not self.session_id:
            return None
        
        try:
            response = requests.get(
                f"{self.server_url}/api/results/{self.session_id}",
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                print(f"❌ Error obteniendo resultados: {response.text}")
                
        except Exception as e:
            print(f"❌ Error: {e}")
        
        return None
    
    def set_callbacks(self,
                     on_progress: Callable = None,
                     on_detection: Callable = None,
                     on_complete: Callable = None):
        """
        Configura callbacks para eventos
        
        Args:
            on_progress: Callback(status_dict) - llamado con estado del progreso
            on_detection: Callback(frame, detections) - llamado con cada batch de detecciones
            on_complete: Callback(summary) - llamado al completar
        """
        self.on_progress_callback = on_progress
        self.on_detection_callback = on_detection
        self.on_complete_callback = on_complete


# ============================================================================
# EJEMPLO DE USO
# ============================================================================

def example_usage():
    """Ejemplo de cómo usar el cliente remoto"""
    
    print("\n" + "="*70)
    print("🔌 CLIENTE DE PROCESAMIENTO REMOTO - EJEMPLO")
    print("="*70 + "\n")
    
    # Crear cliente
    client = RemoteVideoProcessor(server_url="http://localhost:5000")
    
    # Verificar servidor
    if not client.check_server():
        print("❌ Servidor no disponible. Asegúrate de ejecutar video_processing_server.py")
        return
    
    # Configurar callbacks
    def on_progress(status):
        print(f"📊 Progreso: {status['progress']:.1f}% "
              f"({status['current_frame']}/{status['total_frames']} frames)")
    
    def on_detection(frame, detections):
        print(f"🚗 Frame {frame}: {len(detections)} detecciones")
    
    def on_complete(summary):
        print(f"\n✅ Completado: {summary['total_detections']} detecciones totales")
    
    client.set_callbacks(
        on_progress=on_progress,
        on_detection=on_detection,
        on_complete=on_complete
    )
    
    # Subir video
    video_path = "data/videos/PC1.mp4"
    config = {
        'tracker': 'botsort',
        'conf_threshold': 0.35
    }
    
    session_id = client.upload_video(video_path, config)
    if not session_id:
        return
    
    # Iniciar procesamiento
    if not client.start_processing():
        return
    
    # Monitorear progreso
    while client.processing:
        status = client.get_status()
        if status:
            # El callback on_progress ya se llama automáticamente
            pass
        time.sleep(2)
    
    # Obtener resultados completos
    results = client.get_all_results()
    if results:
        print(f"\n📈 Resultados finales:")
        print(f"   Total detecciones: {len(results['detections'])}")
        print(f"   FPS: {results['fps']:.2f}")
        print(f"   Total frames: {results['total_frames']}")


if __name__ == "__main__":
    example_usage()

#!/usr/bin/env python3
"""
SERVIDOR DE PROCESAMIENTO - Para ejecutar en servidor con GPU
Recibe videos, procesa con YOLO + tracking, envía resultados en tiempo real
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
from pathlib import Path
import json
import threading
import queue
import time
from datetime import datetime
import base64
import io
from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

# Configuración
UPLOAD_FOLDER = Path("uploads")
RESULTS_FOLDER = Path("results")
UPLOAD_FOLDER.mkdir(exist_ok=True)
RESULTS_FOLDER.mkdir(exist_ok=True)

# Estado global
processing_status = {}
results_queue = {}

# Clases de vehículos
VEHICLE_CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

class VideoProcessor:
    """Procesa video con YOLO + tracking"""
    
    def __init__(self, video_path, session_id, config):
        self.video_path = video_path
        self.session_id = session_id
        self.config = config
        self.model = None
        self.results_queue = queue.Queue()
        
    def process(self):
        """Procesa el video frame por frame"""
        try:
            # Cargar modelo
            print(f"[{self.session_id}] Cargando modelo YOLO...")
            self.model = YOLO('yolov8m.pt')
            
            # Abrir video
            cap = cv2.VideoCapture(str(self.video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            processing_status[self.session_id] = {
                'status': 'processing',
                'progress': 0,
                'total_frames': total_frames,
                'current_frame': 0,
                'fps': fps,
                'detections': []
            }
            
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detección + Tracking
                results = self.model.track(
                    frame,
                    persist=True,
                    tracker=f"{self.config.get('tracker', 'botsort')}.yaml",
                    conf=self.config.get('conf_threshold', 0.35),
                    classes=list(VEHICLE_CLASSES.keys()),
                    verbose=False
                )
                
                # Procesar detecciones
                detections = []
                if results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                    classes = results[0].boxes.cls.cpu().numpy().astype(int)
                    confidences = results[0].boxes.conf.cpu().numpy()
                    
                    for box, track_id, cls, conf in zip(boxes, track_ids, classes, confidences):
                        x1, y1, x2, y2 = box
                        cx = (x1 + x2) / 2
                        cy = (y1 + y2) / 2
                        
                        detection = {
                            'frame': frame_count,
                            'track_id': int(track_id),
                            'class': VEHICLE_CLASSES.get(cls, 'unknown'),
                            'confidence': float(conf),
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'center': [float(cx), float(cy)]
                        }
                        detections.append(detection)
                
                # Actualizar estado
                processing_status[self.session_id]['current_frame'] = frame_count
                processing_status[self.session_id]['progress'] = (frame_count / total_frames) * 100
                processing_status[self.session_id]['detections'].extend(detections)
                
                # Enviar detecciones en tiempo real cada 5 frames
                if frame_count % 5 == 0 and detections:
                    self.results_queue.put({
                        'type': 'detections',
                        'frame': frame_count,
                        'data': detections
                    })
            
            cap.release()
            
            # Procesamiento completado
            processing_status[self.session_id]['status'] = 'completed'
            self.results_queue.put({
                'type': 'completed',
                'total_detections': len(processing_status[self.session_id]['detections'])
            })
            
            print(f"[{self.session_id}] Procesamiento completado")
            
        except Exception as e:
            processing_status[self.session_id]['status'] = 'error'
            processing_status[self.session_id]['error'] = str(e)
            print(f"[{self.session_id}] Error: {e}")


@app.route('/api/upload', methods=['POST'])
def upload_video():
    """Recibe video del cliente"""
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file'}), 400
        
        video_file = request.files['video']
        session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Guardar video
        video_path = UPLOAD_FOLDER / f"{session_id}_{video_file.filename}"
        video_file.save(video_path)
        
        # Obtener configuración
        config = json.loads(request.form.get('config', '{}'))
        
        print(f"[{session_id}] Video recibido: {video_file.filename}")
        
        return jsonify({
            'session_id': session_id,
            'filename': video_file.filename,
            'message': 'Video uploaded successfully'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/process/<session_id>', methods=['POST'])
def start_processing(session_id):
    """Inicia el procesamiento del video"""
    try:
        # Buscar archivo de video
        video_files = list(UPLOAD_FOLDER.glob(f"{session_id}_*"))
        if not video_files:
            return jsonify({'error': 'Video not found'}), 404
        
        video_path = video_files[0]
        config = request.json or {}
        
        # Crear procesador
        processor = VideoProcessor(video_path, session_id, config)
        results_queue[session_id] = processor.results_queue
        
        # Iniciar procesamiento en thread separado
        thread = threading.Thread(target=processor.process, daemon=True)
        thread.start()
        
        return jsonify({
            'session_id': session_id,
            'message': 'Processing started'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/status/<session_id>', methods=['GET'])
def get_status(session_id):
    """Obtiene el estado del procesamiento"""
    if session_id not in processing_status:
        return jsonify({'error': 'Session not found'}), 404
    
    status = processing_status[session_id].copy()
    # No enviar todas las detecciones en cada request (solo stats)
    status['total_detections'] = len(status.get('detections', []))
    status.pop('detections', None)
    
    return jsonify(status)


@app.route('/api/stream/<session_id>', methods=['GET'])
def stream_results(session_id):
    """Stream de resultados en tiempo real (Server-Sent Events)"""
    def generate():
        if session_id not in results_queue:
            yield f"data: {json.dumps({'error': 'Session not found'})}\n\n"
            return
        
        q = results_queue[session_id]
        
        while True:
            try:
                # Timeout para permitir heartbeat
                result = q.get(timeout=5)
                yield f"data: {json.dumps(result)}\n\n"
                
                if result.get('type') == 'completed':
                    break
                    
            except queue.Empty:
                # Heartbeat para mantener conexión viva
                yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"
                
    return app.response_class(
        generate(),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no'
        }
    )


@app.route('/api/results/<session_id>', methods=['GET'])
def get_results(session_id):
    """Obtiene todos los resultados del procesamiento"""
    if session_id not in processing_status:
        return jsonify({'error': 'Session not found'}), 404
    
    status = processing_status[session_id]
    
    if status['status'] != 'completed':
        return jsonify({'error': 'Processing not completed'}), 400
    
    return jsonify({
        'session_id': session_id,
        'detections': status['detections'],
        'fps': status['fps'],
        'total_frames': status['total_frames']
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check del servidor"""
    import torch
    
    return jsonify({
        'status': 'ok',
        'gpu_available': torch.cuda.is_available(),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'active_sessions': len(processing_status)
    })


if __name__ == '__main__':
    print("="*70)
    print("🚀 SERVIDOR DE PROCESAMIENTO DE VIDEO")
    print("="*70)
    
    import torch
    print(f"\n🎮 GPU: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   {torch.cuda.get_device_name(0)}")
    
    print(f"\n📁 Upload folder: {UPLOAD_FOLDER}")
    print(f"📁 Results folder: {RESULTS_FOLDER}")
    
    print("\n🌐 Servidor escuchando en:")
    print("   http://0.0.0.0:5000")
    print("="*70 + "\n")
    
    # Ejecutar servidor
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

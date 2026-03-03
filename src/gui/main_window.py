#!/usr/bin/env python3
"""
Ventana principal de la aplicación Traffic Analyzer
"""
import os
import sys
from pathlib import Path
from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtCore import Qt, pyqtSignal, QThread
import cv2
import numpy as np

from src.core.video_processor import VideoProcessor
from src.export.excel_exporter import ExcelExporter


class ProcessingThread(QThread):
    """Thread para procesar video sin bloquear la UI"""
    
    progress_update = pyqtSignal(int, int)  # frame_actual, total_frames
    frame_ready = pyqtSignal(np.ndarray)  # frame procesado
    finished = pyqtSignal(bool, str)  # success, message
    log_message = pyqtSignal(str)
    
    def __init__(self, video_path, processor, max_frames=None):
        super().__init__()
        self.video_path = video_path
        self.processor = processor
        self.max_frames = max_frames
        self.is_running = True
    
    def run(self):
        """Ejecuta el procesamiento del video"""
        try:
            cap = cv2.VideoCapture(self.video_path)
            
            if not cap.isOpened():
                self.finished.emit(False, f"No se pudo abrir el video: {self.video_path}")
                return
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            
            if self.max_frames:
                total_frames = min(total_frames, self.max_frames)
            
            self.log_message.emit(f"Procesando video: {Path(self.video_path).name}")
            self.log_message.emit(f"Total frames: {total_frames}, FPS: {fps:.2f}")
            
            frame_idx = 0
            
            while self.is_running:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                frame_idx += 1
                
                # Detectar objetos
                detections = self.processor.detect_frame(frame)
                
                # Actualizar tracker
                tracks = self.processor.track_frame(detections)
                
                # Actualizar historial
                self.processor.update_history(frame_idx, tracks)
                
                # Dibujar anotaciones
                annotated_frame = self.processor.draw_tracks(frame, tracks)
                
                # Emitir señales
                self.progress_update.emit(frame_idx, total_frames)
                self.frame_ready.emit(annotated_frame)
                
                if self.max_frames and frame_idx >= self.max_frames:
                    break
                
                # Pequeña pausa para no saturar
                self.msleep(1)
            
            cap.release()
            
            if self.is_running:
                stats = self.processor.get_statistics()
                msg = f"Procesamiento completado. {stats['total_vehicles']} vehículos detectados."
                self.finished.emit(True, msg)
            else:
                self.finished.emit(False, "Procesamiento cancelado")
                
        except Exception as e:
            self.finished.emit(False, f"Error: {str(e)}")
    
    def stop(self):
        """Detiene el procesamiento"""
        self.is_running = False


class MainWindow(QtWidgets.QMainWindow):
    """Ventana principal de la aplicación"""
    
    def __init__(self):
        super().__init__()
        self.processor = None
        self.processing_thread = None
        self.current_video_path = None
        
        self.init_ui()
    
    def init_ui(self):
        """Inicializa la interfaz de usuario"""
        self.setWindowTitle("Traffic Analyzer - Análisis de Tráfico Vehicular")
        self.setGeometry(100, 100, 1200, 800)
        
        # Widget central
        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        
        # Layout principal
        main_layout = QtWidgets.QVBoxLayout(central_widget)
        
        # Sección de configuración
        config_group = self.create_config_section()
        main_layout.addWidget(config_group)
        
        # Sección de visualización
        viz_group = self.create_visualization_section()
        main_layout.addWidget(viz_group)
        
        # Sección de control
        control_group = self.create_control_section()
        main_layout.addWidget(control_group)
        
        # Sección de estadísticas
        stats_group = self.create_stats_section()
        main_layout.addWidget(stats_group)
        
        # Barra de estado
        self.statusBar().showMessage("Listo")
        
        # Menú
        self.create_menu()
    
    def create_menu(self):
        """Crea el menú de la aplicación"""
        menubar = self.menuBar()
        
        # Menú Archivo
        file_menu = menubar.addMenu('Archivo')
        
        open_action = QtWidgets.QAction('Abrir Video', self)
        open_action.setShortcut('Ctrl+O')
        open_action.triggered.connect(self.open_video)
        file_menu.addAction(open_action)
        
        file_menu.addSeparator()
        
        export_excel_action = QtWidgets.QAction('Exportar a Excel', self)
        export_excel_action.setShortcut('Ctrl+E')
        export_excel_action.triggered.connect(lambda: self.export_results('xlsx'))
        file_menu.addAction(export_excel_action)
        
        export_csv_action = QtWidgets.QAction('Exportar a CSV', self)
        export_csv_action.triggered.connect(lambda: self.export_results('csv'))
        file_menu.addAction(export_csv_action)
        
        file_menu.addSeparator()
        
        exit_action = QtWidgets.QAction('Salir', self)
        exit_action.setShortcut('Ctrl+Q')
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Menú Ayuda
        help_menu = menubar.addMenu('Ayuda')
        
        about_action = QtWidgets.QAction('Acerca de', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
    
    def create_config_section(self):
        """Crea la sección de configuración"""
        group = QtWidgets.QGroupBox("Configuración")
        layout = QtWidgets.QHBoxLayout()
        
        # Selector de video
        layout.addWidget(QtWidgets.QLabel("Video:"))
        self.video_path_edit = QtWidgets.QLineEdit()
        self.video_path_edit.setReadOnly(True)
        layout.addWidget(self.video_path_edit)
        
        browse_btn = QtWidgets.QPushButton("Examinar")
        browse_btn.clicked.connect(self.open_video)
        layout.addWidget(browse_btn)
        
        # Tracker
        layout.addWidget(QtWidgets.QLabel("Tracker:"))
        self.tracker_combo = QtWidgets.QComboBox()
        self.tracker_combo.addItems(['bytetrack', 'sort', 'deepsort'])
        layout.addWidget(self.tracker_combo)
        
        # Confianza
        layout.addWidget(QtWidgets.QLabel("Confianza:"))
        self.conf_spin = QtWidgets.QDoubleSpinBox()
        self.conf_spin.setRange(0.1, 0.9)
        self.conf_spin.setValue(0.3)
        self.conf_spin.setSingleStep(0.05)
        layout.addWidget(self.conf_spin)
        
        # Max frames
        layout.addWidget(QtWidgets.QLabel("Frames máx:"))
        self.max_frames_spin = QtWidgets.QSpinBox()
        self.max_frames_spin.setRange(0, 100000)
        self.max_frames_spin.setValue(0)
        self.max_frames_spin.setSpecialValueText("Todos")
        layout.addWidget(self.max_frames_spin)
        
        group.setLayout(layout)
        return group
    
    def create_visualization_section(self):
        """Crea la sección de visualización"""
        group = QtWidgets.QGroupBox("Visualización")
        layout = QtWidgets.QVBoxLayout()
        
        # Label para mostrar frames
        self.video_label = QtWidgets.QLabel()
        self.video_label.setMinimumSize(800, 450)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; border: 2px solid gray;")
        self.video_label.setText("Ningún video cargado")
        
        layout.addWidget(self.video_label)
        
        # Barra de progreso
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        
        group.setLayout(layout)
        return group
    
    def create_control_section(self):
        """Crea la sección de controles"""
        group = QtWidgets.QGroupBox("Control")
        layout = QtWidgets.QHBoxLayout()
        
        self.process_btn = QtWidgets.QPushButton("Procesar Video")
        self.process_btn.clicked.connect(self.process_video)
        self.process_btn.setEnabled(False)
        layout.addWidget(self.process_btn)
        
        self.stop_btn = QtWidgets.QPushButton("Detener")
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)
        layout.addWidget(self.stop_btn)
        
        self.export_btn = QtWidgets.QPushButton("Exportar Resultados")
        self.export_btn.clicked.connect(lambda: self.export_results('xlsx'))
        self.export_btn.setEnabled(False)
        layout.addWidget(self.export_btn)
        
        layout.addStretch()
        
        group.setLayout(layout)
        return group
    
    def create_stats_section(self):
        """Crea la sección de estadísticas"""
        group = QtWidgets.QGroupBox("Estadísticas")
        layout = QtWidgets.QHBoxLayout()
        
        self.stats_label = QtWidgets.QLabel("No hay datos procesados")
        layout.addWidget(self.stats_label)
        
        # Log de mensajes
        self.log_text = QtWidgets.QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(100)
        layout.addWidget(self.log_text)
        
        group.setLayout(layout)
        return group
    
    def open_video(self):
        """Abre un video para procesar"""
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Seleccionar video",
            "",
            "Videos (*.mp4 *.avi *.mov *.mkv);;Todos los archivos (*)"
        )
        
        if file_path:
            self.current_video_path = file_path
            self.video_path_edit.setText(file_path)
            self.process_btn.setEnabled(True)
            self.log_message(f"Video cargado: {Path(file_path).name}")
            
            # Mostrar primer frame
            self.show_first_frame(file_path)
    
    def show_first_frame(self, video_path):
        """Muestra el primer frame del video"""
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            self.display_frame(frame)
    
    def process_video(self):
        """Inicia el procesamiento del video"""
        if not self.current_video_path:
            QtWidgets.QMessageBox.warning(self, "Advertencia", "Seleccione un video primero")
            return
        
        # Inicializar procesador
        tracker_type = self.tracker_combo.currentText()
        conf = self.conf_spin.value()
        
        self.processor = VideoProcessor(
            conf_threshold=conf,
            tracker_type=tracker_type
        )
        
        # Configurar UI
        self.process_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.log_text.clear()
        
        # Iniciar thread de procesamiento
        max_frames = self.max_frames_spin.value() if self.max_frames_spin.value() > 0 else None
        
        self.processing_thread = ProcessingThread(
            self.current_video_path,
            self.processor,
            max_frames
        )
        
        self.processing_thread.progress_update.connect(self.update_progress)
        self.processing_thread.frame_ready.connect(self.display_frame)
        self.processing_thread.finished.connect(self.processing_finished)
        self.processing_thread.log_message.connect(self.log_message)
        
        self.processing_thread.start()
        self.log_message("Procesamiento iniciado...")
    
    def stop_processing(self):
        """Detiene el procesamiento"""
        if self.processing_thread:
            self.processing_thread.stop()
            self.log_message("Deteniendo procesamiento...")
    
    def update_progress(self, current, total):
        """Actualiza la barra de progreso"""
        if total > 0:
            progress = int((current / total) * 100)
            self.progress_bar.setValue(progress)
            self.statusBar().showMessage(f"Procesando frame {current} de {total}")
    
    def display_frame(self, frame):
        """Muestra un frame en el label"""
        # Convertir de BGR a RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Redimensionar para ajustar al label
        h, w, ch = rgb_frame.shape
        label_w = self.video_label.width()
        label_h = self.video_label.height()
        
        # Calcular escala manteniendo aspecto
        scale = min(label_w / w, label_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        resized = cv2.resize(rgb_frame, (new_w, new_h))
        
        # Convertir a QImage y mostrar
        bytes_per_line = ch * new_w
        qt_image = QtGui.QImage(resized.data, new_w, new_h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pixmap = QtGui.QPixmap.fromImage(qt_image)
        
        self.video_label.setPixmap(pixmap)
    
    def processing_finished(self, success, message):
        """Callback cuando termina el procesamiento"""
        self.process_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        
        if success:
            self.export_btn.setEnabled(True)
            stats = self.processor.get_statistics()
            self.update_statistics(stats)
            QtWidgets.QMessageBox.information(self, "Éxito", message)
        else:
            QtWidgets.QMessageBox.warning(self, "Error", message)
        
        self.log_message(message)
        self.statusBar().showMessage("Listo")
    
    def update_statistics(self, stats):
        """Actualiza la visualización de estadísticas"""
        text = f"""
        Total Vehículos: {stats['total_vehicles']}
        Duración Promedio: {stats['avg_duration']:.1f} frames
        Duración Máxima: {stats['max_duration']} frames
        Duración Mínima: {stats['min_duration']} frames
        """
        self.stats_label.setText(text)
    
    def log_message(self, message):
        """Agrega un mensaje al log"""
        self.log_text.append(message)
    
    def export_results(self, format='xlsx'):
        """Exporta los resultados"""
        if not self.processor or not self.processor.track_history:
            QtWidgets.QMessageBox.warning(self, "Advertencia", "No hay datos para exportar")
            return
        
        # Seleccionar archivo de salida
        ext = 'xlsx' if format == 'xlsx' else 'csv'
        file_filter = f"Excel (*.{ext})" if ext == 'xlsx' else "CSV (*.csv)"
        
        output_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Guardar resultados",
            f"resultados_trafico.{ext}",
            file_filter
        )
        
        if output_path:
            success = ExcelExporter.export_track_history(
                self.processor.track_history,
                output_path,
                format
            )
            
            if success:
                QtWidgets.QMessageBox.information(
                    self,
                    "Éxito",
                    f"Resultados exportados a:\n{output_path}"
                )
                self.log_message(f"Exportado a: {output_path}")
            else:
                QtWidgets.QMessageBox.warning(self, "Error", "No se pudo exportar")
    
    def show_about(self):
        """Muestra información sobre la aplicación"""
        QtWidgets.QMessageBox.about(
            self,
            "Acerca de Traffic Analyzer",
            """
            <h3>Traffic Analyzer v1.0</h3>
            <p>Aplicación de análisis de tráfico vehicular usando YOLO y tracking multi-objeto.</p>
            <p><b>Características:</b></p>
            <ul>
            <li>Detección de vehículos con YOLOv8</li>
            <li>Tracking con ByteTrack, SORT o DeepSORT</li>
            <li>Exportación a Excel/CSV</li>
            <li>Análisis estadístico</li>
            </ul>
            """
        )
    
    def closeEvent(self, event):
        """Maneja el cierre de la ventana"""
        if self.processing_thread and self.processing_thread.isRunning():
            reply = QtWidgets.QMessageBox.question(
                self,
                'Confirmar salida',
                'Hay un procesamiento en curso. ¿Desea salir de todas formas?',
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No
            )
            
            if reply == QtWidgets.QMessageBox.Yes:
                self.processing_thread.stop()
                self.processing_thread.wait()
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()

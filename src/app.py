#!/usr/bin/env python3
"""
Traffic Analyzer - Aplicación avanzada con reproductor de video y checkpoints
"""
import sys
import os
from pathlib import Path
from typing import Tuple
import customtkinter as ctk
from tkinter import filedialog, messagebox, colorchooser, Canvas
import threading
import cv2
import numpy as np
from PIL import Image, ImageTk
import time
import json

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.core.vehicle_detector import VehicleDetector
from src.export.excel_exporter import (
    ExcelExporter, RealtimeCSVWriter, JourneyCSVWriter,
    build_vehicle_annotation, build_crossing_detail_rows,
    normalize_crossing_entry, confidence_level
)
from src.core.road_intersection import RoadIntersection
from src.core.intersection_editor import IntersectionEditor

# Mapeo de clases COCO a tipos de vehículos
VEHICLE_CLASSES = {
    2: 'car',
    3: 'motorcycle', 
    5: 'bus',
    7: 'truck'
}


class CheckpointLine:
    """Representa una línea de checkpoint para contar vehículos"""
    
    def __init__(self, name, p1, p2, color=(255, 0, 0)):
        self.name = name
        self.p1 = p1  # (x1, y1)
        self.p2 = p2  # (x2, y2)
        self.color = color
        self.crossings = {}  # {track_id: {'direction': 'in'/'out', 'frame': int}}
        self.crossing_history = []  # Lista de todos los cruces: [{'track_id': X, 'direction': 'in', 'frame': Y, 'timestamp': Z}]
        
    def check_crossing(self, track_id, prev_pos, curr_pos, frame_idx):
        """Verifica si el centro del vehículo cruzó la línea del checkpoint"""
        if prev_pos is None or curr_pos is None:
            return None
        
        # Verificar si el centro cruzó la línea (cualquier ángulo, excepto paralelo)
        crossed, intersection_point = self.check_line_crossing(prev_pos, curr_pos)
        
        if crossed:
            # Determinar dirección basándose en el vector de movimiento perpendicular
            direction = self.get_crossing_direction(prev_pos, curr_pos)
            
            # Registrar en historial (permitir múltiples cruces)
            import time
            crossing_data = {
                'track_id': track_id,
                'direction': direction,
                'frame': frame_idx,
                'timestamp': time.time(),
                'checkpoint': self.name,
                'position': intersection_point  # Punto exacto de cruce
            }
            self.crossing_history.append(crossing_data)
            
            # Actualizar registro principal (último cruce)
            self.crossings[track_id] = {
                'direction': direction, 
                'frame': frame_idx,
                'position': intersection_point
            }
            
            return direction
        
        return None
    
    def check_line_crossing(self, prev_center, curr_center):
        """
        Verifica si el centro del vehículo cruzó la línea del checkpoint.
        Acepta cualquier ángulo de cruce (no requiere perpendicular estricto).
        Usa cambio de lado respecto a la línea para detectar cruces.
        Retorna (crossed: bool, intersection_point: tuple)
        """
        # Usar intersección entre los segmentos (p1-p2) y (prev_center-curr_center)
        # para obtener un punto de cruce preciso y robusto ante tamaños grandes.
        x1, y1 = float(self.p1[0]), float(self.p1[1])
        x2, y2 = float(self.p2[0]), float(self.p2[1])

        x3, y3 = float(prev_center[0]), float(prev_center[1])
        x4, y4 = float(curr_center[0]), float(curr_center[1])

        # Parámetros de las rectas: p = p1 + r*(p2-p1), q = p3 + s*(p4-p3)
        r_x, r_y = x2 - x1, y2 - y1
        s_x, s_y = x4 - x3, y4 - y3

        # Determinante (r x s)
        denom = r_x * s_y - r_y * s_x

        eps = 1e-9
        if abs(denom) < eps:
            # Paralelas o casi paralelas: no consideramos cruce confiable
            return False, None

        # Vector from p1 to p3
        px, py = x3 - x1, y3 - y1

        # r x (p3 - p1)
        numerator_r = px * s_y - py * s_x
        # s x (p3 - p1)
        numerator_s = px * r_y - py * r_x

        r = numerator_r / denom
        s = numerator_s / denom

        # Si r in [0,1] y s in [0,1] hay intersección dentro de los segmentos
        if -eps <= r <= 1 + eps and -eps <= s <= 1 + eps:
            ix = x1 + r * r_x
            iy = y1 + r * r_y
            return True, (float(ix), float(iy))

        return False, None
    
    def get_crossing_direction(self, prev_pos, curr_pos):
        """Determina la dirección del cruce"""
        # Calcular el producto cruzado para determinar el lado
        lx, ly = float(self.p2[0] - self.p1[0]), float(self.p2[1] - self.p1[1])
        pvx, pvy = float(prev_pos[0] - self.p1[0]), float(prev_pos[1] - self.p1[1])
        cvx, cvy = float(curr_pos[0] - self.p1[0]), float(curr_pos[1] - self.p1[1])

        prev_cross = lx * pvy - ly * pvx
        curr_cross = lx * cvy - ly * cvx

        # Tolerancia para evitar falsos positivos en puntos cercanos a la línea
        eps = 1e-9
        if prev_cross < -eps and curr_cross > eps:
            return 'entrada'
        elif prev_cross > eps and curr_cross < -eps:
            return 'salida'

        return 'desconocido'


class VideoPlayer:
    """Reproductor de video con controles"""
    
    def __init__(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.current_frame = 0
        self.is_playing = False
        self.is_paused = False
        
    def get_frame(self, frame_number=None):
        """Obtiene un frame específico"""
        if frame_number is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            self.current_frame = frame_number
        
        ret, frame = self.cap.read()
        if ret:
            self.current_frame += 1
        return ret, frame
    
    def seek(self, frame_number):
        """Salta a un frame específico"""
        self.current_frame = max(0, min(frame_number, self.total_frames - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
    
    def release(self):
        """Libera el video"""
        if self.cap:
            self.cap.release()


class TrafficAnalyzerAdvanced(ctk.CTk):
    """Aplicación avanzada con reproductor y checkpoints"""
    
    def __init__(self):
        super().__init__()
        
        self.title("Traffic Analyzer Pro - Análisis con Checkpoints")
        self.geometry("1600x1000")
        
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        # Variables
        self.video_path = None
        self.video_player = None
        self.detector = None
        self.processing = False
        self.processing_thread = None
        self.checkpoints = []
        self.checkpoint_mode = False
        self.temp_checkpoint_points = []
        self.previous_positions = {}  # {track_id: (cx, cy)}
        self.vehicle_journeys = {}  # {track_id: [{'checkpoint': 'CP1', 'direction': 'in', 'frame': 100, 'timestamp': 3.33, 'vehicle_class': 'car'}, ...]}
        self.realtime_csv_writer = None  # Writer para CSV en tiempo real
        self.current_display_frame = None  # Frame actual mostrado
        self.cached_motion_speed = None  # Cache del análisis de velocidad automático
        self.last_frame_size = None  # Tamaño del frame original
        self.canvas_scale = 1.0  # Escala actual del canvas
        self.canvas_offset_x = 0  # Offset X del canvas
        self.canvas_offset_y = 0  # Offset Y del canvas
        self.canvas_display_w = 0  # Ancho de la imagen mostrada
        self.canvas_display_h = 0  # Alto de la imagen mostrada
        self.canvas_image_id = None  # ID de la imagen en el canvas
        self.canvas_image_ref = None  # Referencia a la imagen PhotoImage
        self.vehicles_written_to_excel = set()  # IDs de vehículos ya anotados
        self._checkpoint_was_active_before_play = False  # Flag para restaurar modo tras pausa

        # Sistema de anotación completa (categoría, confianza, orden de llegada, calle origen/destino)
        self.journey_csv_writer = None  # Writer CSV con el resumen de anotación de cada vehículo
        self.journey_csv_path = None
        self.vehicle_arrival_order = {}  # {track_id: orden_de_llegada}
        self.next_arrival_order = 1  # Contador incremental de orden de llegada
        self.completed_vehicle_records = []  # Resumen anotado de cada vehículo (para el Excel final)
        self.crossing_detail_rows = []  # Una fila por cada cruce/checkpoint/calle atravesado
        
        # Sistema nuevo: intersecciones de caminos
        self.intersections = []  # Lista de RoadIntersection
        self.intersection_mode = False  # Modo de creación de intersecciones
        self.intersection_editor = IntersectionEditor(on_change_callback=self._on_intersection_change)
        self.editing_intersection_idx = None  # Índice de la intersección siendo editada
        
        # Cargar configuración
        self.config_data = self.load_config()
        
        # Crear interfaz
        self.create_ui()
    
    def load_config(self):
        """Carga la configuración desde config.json"""
        config_path = ROOT_DIR / 'config' / 'config.json'
        try:
            if config_path.exists():
                with open(config_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                print(f"⚠️  No se encontró config.json en {config_path}")
                return {}
        except Exception as e:
            print(f"⚠️  Error cargando config.json: {e}")
            return {}
    
    def _on_intersection_change(self):
        """Callback cuando cambia la intersección siendo editada."""
        if self.current_display_frame is not None:
            self.display_frame(self.current_display_frame, [])
        
    def create_ui(self):
        """Crea la interfaz de usuario - diseño Dashboard Pro"""
        self.configure(fg_color="#0f172a")
        self.grid_columnconfigure(0, weight=0, minsize=280)  # Sidebar con ancho mínimo
        self.grid_columnconfigure(1, weight=1)  # Main panel crece
        self.grid_rowconfigure(0, weight=1)

        # Panel lateral
        self.create_sidebar()

        # Panel principal
        self.create_main_panel()

    def create_sidebar(self):
        """Panel lateral - estilo Dashboard HTML"""
        # Colores del tema
        BG = "#1e293b"
        BORDER = "#334155"
        BTN_BLUE = "#3b82f6"
        BTN_GREEN = "#10b981"
        BTN_RED = "#ef4444"
        TXT_MUTED = "#94a3b8"
        TXT_HEADER = "#f1f5f9"

        sidebar = ctk.CTkFrame(self, corner_radius=0,
                               fg_color=BG, border_width=1, border_color=BORDER)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_rowconfigure(8, weight=1)  # Spacer crece
        sidebar.grid_columnconfigure(0, weight=1)

        # ── HEADER ──────────────────────────────────────────────
        header_frame = ctk.CTkFrame(sidebar, fg_color="transparent",
                                    border_width=0, corner_radius=0)
        header_frame.grid(row=0, column=0, sticky="ew", padx=0, pady=0)
        ctk.CTkFrame(header_frame, height=1, fg_color=BORDER, corner_radius=0).pack(fill="x", side="bottom")
        inner_h = ctk.CTkFrame(header_frame, fg_color="transparent")
        inner_h.pack(fill="x", padx=20, pady=18)

        title_row = ctk.CTkFrame(inner_h, fg_color="transparent")
        title_row.pack(fill="x")
        ctk.CTkLabel(title_row, text="⬟", font=ctk.CTkFont(size=26),
                     text_color=BTN_RED).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(title_row, text="TRAFFIC ANALYZER",
                     font=ctk.CTkFont(family="Courier", size=14, weight="bold"),
                     text_color=TXT_HEADER).pack(side="left")

        ctk.CTkLabel(inner_h, text="Advanced CV Engine",
                     font=ctk.CTkFont(size=9),
                     text_color=TXT_MUTED).pack(anchor="w", padx=(36, 0))

        # ── VIDEO SOURCE ─────────────────────────────────────────
        section_pad = {"padx": 20, "pady": (16, 4)}

        self._sidebar_section(sidebar, row=1, icon="▶", label="Video Source",
                              border=BORDER, muted=TXT_MUTED)

        vid_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        vid_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 4))
        vid_frame.grid_columnconfigure(0, weight=1)

        self.video_entry = ctk.CTkEntry(
            vid_frame,
            placeholder_text="No file selected",
            state="readonly",
            fg_color="#0f172a",
            border_color=BORDER,
            text_color=TXT_MUTED,
            height=34,
            font=ctk.CTkFont(size=12)
        )
        self.video_entry.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        ctk.CTkButton(
            vid_frame, text="  Seleccionar Video",
            command=self.select_video,
            fg_color=BTN_BLUE, hover_color="#2563eb",
            height=36, font=ctk.CTkFont(size=12, weight="bold"),
            corner_radius=6
        ).grid(row=1, column=0, sticky="ew")

        # ── ACTIVE CHECKPOINTS ────────────────────────────────────
        self._sidebar_section(sidebar, row=3, icon="◎", label="Active Checkpoints",
                              border=BORDER, muted=TXT_MUTED, icon_color=BTN_RED)

        cp_container = ctk.CTkFrame(sidebar, fg_color="#0f172a",
                                    border_width=1, border_color=BORDER, corner_radius=8)
        cp_container.grid(row=4, column=0, sticky="ew", padx=20, pady=(0, 4))
        cp_container.grid_columnconfigure(0, weight=1)

        self.checkpoint_list_frame = ctk.CTkScrollableFrame(
            cp_container, fg_color="transparent",
            height=90, scrollbar_button_color=BORDER
        )
        self.checkpoint_list_frame.grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        self.checkpoint_list_frame.grid_columnconfigure(0, weight=1)

        self._cp_empty_label = ctk.CTkLabel(
            self.checkpoint_list_frame,
            text="Sin checkpoints definidos",
            font=ctk.CTkFont(size=10),
            text_color=TXT_MUTED
        )
        self._cp_empty_label.grid(row=0, column=0, pady=20)

        # Separador + add button
        ctk.CTkFrame(cp_container, height=1, fg_color=BORDER, corner_radius=0).grid(
            row=1, column=0, sticky="ew", padx=0)
        ctk.CTkButton(
            cp_container, text="＋  Añadir marcador",
            command=self.start_checkpoint_mode,
            fg_color="transparent", hover_color="#1e3a5f",
            text_color=BTN_BLUE, font=ctk.CTkFont(size=11, weight="bold"),
            height=30, corner_radius=0
        ).grid(row=2, column=0, sticky="ew")

        cp_btns = ctk.CTkFrame(sidebar, fg_color="transparent")
        cp_btns.grid(row=5, column=0, sticky="ew", padx=20, pady=(4, 0))
        cp_btns.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            cp_btns, text="✎  Gestionar",
            command=self.start_checkpoint_mode,
            fg_color="#15c57a", hover_color="#0d9668",
            text_color=BTN_GREEN, border_width=1, border_color="#10b981",
            height=30, font=ctk.CTkFont(size=11, weight="bold"), corner_radius=6
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            cp_btns, text="⌫  Limpiar",
            command=self.clear_checkpoints,
            fg_color="#ff6b6b", hover_color="#ce2222",
            text_color=BTN_RED, border_width=1, border_color="#ef4444",
            height=30, font=ctk.CTkFont(size=11, weight="bold"), corner_radius=6
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # ── CONFIGURACIÓN ─────────────────────────────────────────
        self._sidebar_section(sidebar, row=6, icon="⚙", label="Configuración",
                              border=BORDER, muted=TXT_MUTED)

        cfg_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        cfg_frame.grid(row=7, column=0, sticky="ew", padx=20, pady=(0, 8))
        cfg_frame.grid_columnconfigure(0, weight=1)

        # Tracker
        ctk.CTkLabel(cfg_frame, text="ALGORITMO DE TRACKING",
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=TXT_MUTED).grid(row=0, column=0, sticky="w", pady=(0, 2))
        self.tracker_var = ctk.StringVar(value="botsort")
        ctk.CTkOptionMenu(
            cfg_frame,
            values=["botsort (Precisión Alta)", "bytetrack (Velocidad)", "ocsort (Equilibrado)", "sort", "deepsort"],
            variable=self.tracker_var,
            fg_color="#0f172a", button_color="#334155",
            button_hover_color="#475569", dropdown_fg_color="#1e293b",
            text_color=TXT_HEADER, height=34, corner_radius=6,
            font=ctk.CTkFont(size=11)
        ).grid(row=1, column=0, sticky="ew", pady=(0, 10))

        # Confianza
        conf_row = ctk.CTkFrame(cfg_frame, fg_color="transparent")
        conf_row.grid(row=2, column=0, sticky="ew", pady=(0, 2))
        conf_row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(conf_row, text="CONFIANZA MÍNIMA",
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=TXT_MUTED).grid(row=0, column=0, sticky="w")
        self.conf_value_label = ctk.CTkLabel(conf_row, text="35%",
                                              font=ctk.CTkFont(size=11, weight="bold"),
                                              text_color=BTN_BLUE)
        self.conf_value_label.grid(row=0, column=1, sticky="e")

        self.conf_var = ctk.DoubleVar(value=0.35)
        ctk.CTkSlider(
            cfg_frame, from_=0.1, to=0.9,
            variable=self.conf_var,
            command=self.update_conf_label,
            button_color=BTN_BLUE, button_hover_color="#2563eb",
            progress_color=BTN_BLUE, fg_color="#334155",
            height=6
        ).grid(row=3, column=0, sticky="ew", pady=(0, 10))

        # Modo procesado
        ctk.CTkLabel(cfg_frame, text="MODO DE PROCESADO",
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=TXT_MUTED).grid(row=4, column=0, sticky="w", pady=(0, 2))
        self.speed_var = ctk.StringVar(value="auto")
        ctk.CTkOptionMenu(
            cfg_frame,
            values=["Automático (FPS Nativos)", "Tiempo Real (Saltar Frames)",
                    "Secuencial (Máxima Calidad)"],
            variable=self.speed_var,
            fg_color="#0f172a", button_color="#334155",
            button_hover_color="#475569", dropdown_fg_color="#1e293b",
            text_color=TXT_HEADER, height=34, corner_radius=6,
            font=ctk.CTkFont(size=11)
        ).grid(row=5, column=0, sticky="ew")

        # ── SPACER ────────────────────────────────────────────────
        spacer = ctk.CTkFrame(sidebar, fg_color="transparent")
        spacer.grid(row=8, column=0, sticky="nsew")

        # ── BOTONES DE CONTROL ────────────────────────────────────
        sep = ctk.CTkFrame(sidebar, height=1, fg_color=BORDER, corner_radius=0)
        sep.grid(row=9, column=0, sticky="ew")

        ctrl_frame = ctk.CTkFrame(sidebar, fg_color="#0f172a", corner_radius=0)
        ctrl_frame.grid(row=10, column=0, sticky="ew", padx=0, pady=0)
        ctrl_frame.grid_columnconfigure(0, weight=1)

        self.process_btn = ctk.CTkButton(
            ctrl_frame,
            text="  ▶  INICIAR ANÁLISIS",
            command=self.start_processing,
            fg_color=BTN_GREEN, hover_color="#059669",
            height=48, font=ctk.CTkFont(family="Courier", size=13, weight="bold"),
            corner_radius=0
        )
        self.process_btn.grid(row=0, column=0, sticky="ew", padx=0, pady=0)

        stop_pause = ctk.CTkFrame(ctrl_frame, fg_color="transparent")
        stop_pause.grid(row=1, column=0, sticky="ew", padx=16, pady=10)
        stop_pause.grid_columnconfigure((0, 1), weight=1)

        self.stop_btn = ctk.CTkButton(
            stop_pause, text="■  Parar",
            command=self.stop_processing,
            fg_color="#1e293b", hover_color=BTN_RED,
            text_color="#cbd5e1", border_width=1, border_color=BORDER,
            height=36, font=ctk.CTkFont(size=11, weight="bold"),
            state="disabled", corner_radius=6
        )
        self.stop_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.pause_btn = ctk.CTkButton(
            stop_pause, text="⏸  Pausar",
            command=self.toggle_pause,
            fg_color="#1e293b", hover_color=BTN_BLUE,
            text_color="#cbd5e1", border_width=1, border_color=BORDER,
            height=36, font=ctk.CTkFont(size=11, weight="bold"),
            state="disabled", corner_radius=6
        )
        self.pause_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # checkpoint_info (para mensajes en modo checkpoint)
        self.checkpoint_info = ctk.CTkLabel(
            sidebar, text="",
            font=ctk.CTkFont(size=10),
            text_color="#f59e0b"
        )
        self.checkpoint_info.grid(row=11, column=0, pady=(0, 4))

    def _sidebar_section(self, parent, row, icon, label, border, muted, icon_color=None):
        """Helper: título de sección en el sidebar"""
        f = ctk.CTkFrame(parent, fg_color="transparent")
        f.grid(row=row, column=0, sticky="ew", padx=20, pady=(12, 4))
        ctk.CTkLabel(f, text=icon, font=ctk.CTkFont(size=13),
                     text_color=icon_color or muted).pack(side="left", padx=(0, 6))
        ctk.CTkLabel(f, text=label.upper(),
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=muted).pack(side="left")

    def create_main_panel(self):
        """Panel principal - diseño Dashboard HTML"""
        SURFACE = "#1e293b"
        BG = "#0f172a"
        BORDER = "#334155"
        BTN_BLUE = "#3b82f6"
        TXT_MUTED = "#64748b"
        TXT_HEADER = "#94a3b8"

        main = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_rowconfigure(1, weight=1)   # video crece
        main.grid_columnconfigure(0, weight=1)

        # ── TOPBAR ────────────────────────────────────────────────
        topbar = ctk.CTkFrame(main, height=52, fg_color=SURFACE,
                              corner_radius=0, border_width=1,
                              border_color=BORDER)
        topbar.grid(row=0, column=0, sticky="ew")
        topbar.grid_propagate(False)
        topbar.grid_columnconfigure(0, weight=1)
        topbar.grid_columnconfigure(1, weight=0)

        left_tb = ctk.CTkFrame(topbar, fg_color="transparent")
        left_tb.grid(row=0, column=0, sticky="w", padx=16, pady=0)

        ctk.CTkLabel(left_tb, text="◈",
                     font=ctk.CTkFont(size=16), text_color=BTN_BLUE).pack(side="left", pady=14, padx=(0, 6))
        ctk.CTkLabel(left_tb,
                     text="Visualización y Telemetría en Tiempo Real",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color=TXT_HEADER).pack(side="left", pady=14)

        right_tb = ctk.CTkFrame(topbar, fg_color="transparent")
        right_tb.grid(row=0, column=1, sticky="e", padx=20, pady=0)

        status_dot = ctk.CTkFrame(right_tb, fg_color="transparent")
        status_dot.pack(side="left", padx=(0, 16), pady=14)
        self._status_dot = ctk.CTkLabel(status_dot, text="●",
                                         font=ctk.CTkFont(size=12),
                                         text_color="#10b981")
        self._status_dot.pack(side="left")
        self._status_label = ctk.CTkLabel(status_dot, text="READY",
                                           font=ctk.CTkFont(size=9, weight="bold"),
                                           text_color="#10b981")
        self._status_label.pack(side="left", padx=(4, 0))

        # ── CONTENT SCROLL ────────────────────────────────────────
        content = ctk.CTkScrollableFrame(main, fg_color=BG,
                                          scrollbar_button_color=BORDER,
                                          corner_radius=0)
        content.grid(row=1, column=0, sticky="nsew")
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(0, weight=1)

        inner = ctk.CTkFrame(content, fg_color="transparent")
        inner.grid(row=0, column=0, sticky="nsew", padx=20, pady=16)
        inner.grid_columnconfigure(0, weight=1)
        inner.grid_rowconfigure(0, weight=1)  # Video canvas crece
        row_idx = 0

        # ── VIDEO CANVAS ─────────────────────────────────────────
        video_outer = ctk.CTkFrame(inner, fg_color="#000000",
                                    corner_radius=12,
                                    border_width=1, border_color=BORDER)
        video_outer.grid(row=row_idx, column=0, sticky="nsew", pady=(0, 12))
        video_outer.grid_columnconfigure(0, weight=1)
        video_outer.grid_rowconfigure(0, weight=1)
        row_idx += 1

        # Enforce 16:9 aspect container
        canvas_frame = ctk.CTkFrame(video_outer, fg_color="#030712", corner_radius=0)
        canvas_frame.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        canvas_frame.grid_columnconfigure(0, weight=1)
        canvas_frame.grid_rowconfigure(0, weight=1)

        from tkinter import Canvas as TkCanvas
        self.video_canvas = TkCanvas(
            canvas_frame,
            bg="#030712",
            highlightthickness=0,
            cursor="crosshair"
        )
        self.video_canvas.grid(row=0, column=0, sticky="nsew")
        self.video_canvas.bind("<Button-1>", self.on_canvas_click)
        self.video_canvas.bind("<Button-3>", self.on_canvas_right_click)
        self.video_canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.video_canvas.bind("<Motion>", self.on_mouse_move)
        self.canvas_image_id = None
        self.canvas_image_ref = None

        # Placeholder
        self._canvas_placeholder = self.video_canvas.create_text(
            600, 260,
            text="▶  Esperando stream de video...",
            fill="#1e293b",
            font=("Courier", 16, "bold")
        )

        # Timeline + info bar
        timeline_bar = ctk.CTkFrame(video_outer, fg_color="#000000", corner_radius=0)
        timeline_bar.grid(row=1, column=0, sticky="ew", padx=2, pady=(0, 2))
        timeline_bar.grid_columnconfigure(0, weight=1)

        self.timeline_slider = ctk.CTkSlider(
            timeline_bar, from_=0, to=100,
            command=self.on_timeline_change,
            button_color=BTN_BLUE, button_hover_color="#2563eb",
            progress_color=BTN_BLUE, fg_color="#1e293b",
            height=6
        )
        self.timeline_slider.grid(row=0, column=0, sticky="ew", padx=8, pady=(6, 2))
        self.timeline_slider.set(0)

        info_row = ctk.CTkFrame(timeline_bar, fg_color="transparent")
        info_row.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 6))
        info_row.grid_columnconfigure(0, weight=1)

        self.progress_label = ctk.CTkLabel(
            info_row, text="00:00:00  |  FRAME 0/0",
            font=ctk.CTkFont(family="Courier", size=9, weight="bold"),
            text_color=BTN_BLUE
        )
        self.progress_label.grid(row=0, column=0, sticky="w")

        self._fps_label = ctk.CTkLabel(
            info_row, text="FPS: —  |  BUF: —",
            font=ctk.CTkFont(family="Courier", size=9, weight="bold"),
            text_color=TXT_MUTED
        )
        self._fps_label.grid(row=0, column=1, sticky="e")

        # ── ENGINE STATUS BAR ─────────────────────────────────────
        engine_bar = ctk.CTkFrame(inner, fg_color=SURFACE,
                                   border_width=1, border_color=BORDER,
                                   corner_radius=10)
        engine_bar.grid(row=row_idx, column=0, sticky="ew", pady=(0, 12))
        row_idx += 1

        eb_inner = ctk.CTkFrame(engine_bar, fg_color="transparent")
        eb_inner.grid(row=0, column=0, sticky="nsew", padx=16, pady=10)
        eb_inner.grid_columnconfigure(0, weight=1)

        prog_labels = ctk.CTkFrame(eb_inner, fg_color="transparent")
        prog_labels.grid(row=0, column=0, sticky="ew")
        prog_labels.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(prog_labels, text="ESTADO DEL MOTOR DE INFERENCIA",
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=TXT_MUTED).grid(row=0, column=0, sticky="w")
        self._progress_pct_label = ctk.CTkLabel(
            prog_labels, text="0% COMPLETADO",
            font=ctk.CTkFont(size=9, weight="bold"),
            text_color=BTN_BLUE
        )
        self._progress_pct_label.grid(row=0, column=1, sticky="e")

        self.progress_bar = ctk.CTkProgressBar(
            eb_inner, height=10,
            progress_color=BTN_BLUE, fg_color="#0f172a",
            corner_radius=5
        )
        self.progress_bar.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.progress_bar.set(0)

        # ── STAT CARDS ────────────────────────────────────────────
        cards_frame = ctk.CTkFrame(inner, fg_color="transparent")
        cards_frame.grid(row=row_idx, column=0, sticky="ew", pady=(0, 12))
        row_idx += 1
        cards_frame.grid_columnconfigure((0, 1, 2, 3, 4), weight=1)

        CARDS = [
            ("directions", "\u2b1f", "#ef4444", "Total Detectados", "total_vehicles"),
            ("visibility", "\u25c9", "#94a3b8", "Activos en Escena", "current_tracks"),
            ("login",      "\u2192", "#10b981", "Check Entrada",     "total_entries"),
            ("logout",     "\u2190", "#f59e0b", "Check Salida",      "total_exits"),
            ("timer",      "\u231a", "#60a5fa", "Duracion Media",    "avg_duration"),
        ]

        self.stat_cards = {}
        for col, (_, icon, color, label, key) in enumerate(CARDS):
            card = ctk.CTkFrame(cards_frame, fg_color=SURFACE,
                                border_width=1, border_color=BORDER,
                                corner_radius=10)
            card.grid(row=0, column=col, padx=4, sticky="ew")

            ctk.CTkLabel(card, text=icon,
                         font=ctk.CTkFont(size=22),
                         text_color=color).pack(pady=(14, 2))

            val_lbl = ctk.CTkLabel(card, text="0",
                                    font=ctk.CTkFont(family="Courier", size=26, weight="bold"),
                                    text_color="#f1f5f9")
            val_lbl.pack()
            ctk.CTkLabel(card, text=label,
                         font=ctk.CTkFont(size=9, weight="bold"),
                         text_color=TXT_MUTED,
                         justify="center").pack(pady=(2, 14))

            self.stat_cards[key] = val_lbl

        # Also keep legacy keys for compatibility
        self.stat_cards["Total Detectados"] = self.stat_cards["total_vehicles"]
        self.stat_cards["En Pantalla"] = self.stat_cards["current_tracks"]
        self.stat_cards["Entradas"] = self.stat_cards["total_entries"]
        self.stat_cards["Salidas"] = self.stat_cards["total_exits"]
        self.stat_cards["Duración Prom."] = self.stat_cards["avg_duration"]
        self.stat_cards["FPS"] = ctk.CTkLabel(inner, text="")  # dummy

        # ── TRACKING TABLE ────────────────────────────────────────
        table_panel = ctk.CTkFrame(inner, fg_color=SURFACE,
                                    border_width=1, border_color=BORDER,
                                    corner_radius=10)
        table_panel.grid(row=row_idx, column=0, sticky="ew", pady=(0, 12))
        table_panel.grid_columnconfigure(0, weight=1)
        row_idx += 1

        # Table header row
        THEAD_BG = "#0f172a"
        thead = ctk.CTkFrame(table_panel, fg_color=THEAD_BG,
                              corner_radius=0)
        thead.grid(row=0, column=0, sticky="ew", padx=0, pady=0)
        thead.grid_columnconfigure(0, weight=1)
        thead.grid_columnconfigure(1, weight=1)
        thead.grid_columnconfigure(2, weight=2)
        thead.grid_columnconfigure(3, weight=1)

        th_cols = ["ID Vehículo", "Categoría", "Progreso Ruta", "Última Detección"]
        th_weights = [1, 1, 2, 1]
        for i, (txt, w) in enumerate(zip(th_cols, th_weights)):
            ctk.CTkLabel(thead, text=txt,
                         font=ctk.CTkFont(size=9, weight="bold"),
                         text_color="#475569").grid(
                row=0, column=i, padx=16, pady=10, sticky="ew"
            )

        # Scrollable body
        self.table_scroll = ctk.CTkScrollableFrame(
            table_panel, fg_color="transparent",
            scrollbar_button_color=BORDER,
            corner_radius=0
        )
        self.table_scroll.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)
        self.table_scroll.grid_columnconfigure(0, weight=1)
        table_panel.grid_rowconfigure(1, weight=1)

        self.table_empty_label = ctk.CTkLabel(
            self.table_scroll,
            text="≡  Inicie el análisis para poblar la tabla",
            font=ctk.CTkFont(size=11),
            text_color=TXT_MUTED
        )
        self.table_empty_label.grid(row=0, column=0, pady=40)

        self.table_rows = {}
        self.table_row_count = 0

        # Atajos de teclado
        self.bind("<KeyPress-i>", lambda e: self.start_intersection_mode())
        self.bind("<KeyPress-c>", lambda e: self.start_checkpoint_mode())
        self.bind("<KeyPress-a>", lambda e: self.add_vertex_to_intersection())
        self.bind("<KeyPress-d>", lambda e: self.delete_last_vertex_from_intersection())
        self.bind("<Escape>", lambda e: self.cancel_modes())

    
    def update_conf_label(self, value):
        """Actualiza label de confianza"""
        self.conf_value_label.configure(text=f"{float(value):.2f}")
    
    def calculate_adaptive_tracker_params(self, fps):
        """
        Calcula parámetros adaptativos del tracker según el FPS del video
        y análisis de movimiento visual
        
        Args:
            fps: Frames por segundo del video
            
        Returns:
            dict: Parámetros ajustados para el tracker
        """
        # Obtener multiplicador de velocidad manual si está configurado
        speed_setting = self.speed_var.get()
        
        # Analizar velocidad de movimiento del video
        motion_speed = self.analyze_video_motion_speed()
        
        if speed_setting == "auto":
            # Calcular ratio basado en análisis de movimiento
            # motion_speed > 40 = video muy acelerado
            # motion_speed 20-40 = video moderadamente acelerado
            # motion_speed < 20 = video normal
            
            if motion_speed > 60:
                fps_ratio = 4.0  # Video muy acelerado (4x)
                auto_category = "muy acelerado (4x)"
            elif motion_speed > 40:
                fps_ratio = 2.5  # Video bastante acelerado (2.5x)
                auto_category = "bastante acelerado (2.5x)"
            elif motion_speed > 25:
                fps_ratio = 1.5  # Video ligeramente acelerado (1.5x)
                auto_category = "ligeramente acelerado (1.5x)"
            else:
                fps_ratio = 1.0  # Video normal
                auto_category = "normal (1x)"
        elif "1x" in speed_setting:
            fps_ratio = 1.0  # Forzar normal
            auto_category = "forzado 1x"
        elif "2x" in speed_setting:
            fps_ratio = 2.0  # Forzar 2x acelerado
            auto_category = "forzado 2x"
        elif "4x" in speed_setting:
            fps_ratio = 4.0  # Forzar 4x acelerado
            auto_category = "forzado 4x"
        elif "8x" in speed_setting:
            fps_ratio = 8.0  # Forzar 8x time-lapse
            auto_category = "forzado 8x"
        else:
            fps_ratio = fps / 30.0  # Fallback a FPS puro
            auto_category = "fallback FPS"
        
        # Parámetros base para BoT-SORT (optimizados para 30 fps)
        base_max_age = 40
        base_min_hits = 3
        base_iou_threshold = 0.4
        
        # AJUSTE: Reducir max_age para videos acelerados (inverso a time-lapse)
        # En videos acelerados, los vehículos se mueven MÁS rápido
        # Necesitamos MENOS persistencia en frames (pero misma en tiempo real)
        params = {
            'max_age': max(10, int(base_max_age / fps_ratio)),  # REDUCIR para videos acelerados
            'min_hits': max(1, int(base_min_hits / fps_ratio)),  # Reducir también
            'iou_threshold': min(0.6, base_iou_threshold + (0.05 * (fps_ratio - 1))),  # Más tolerante
            'high_conf': 0.25,
            'low_conf': 0.1,
            'appearance_weight': 0.5,
            'proximity_threshold': 0.2
        }
        
        # Calcular persistencia temporal real
        persistence_seconds = params['max_age'] / fps
        
        # Log de ajustes
        print(f"\n🔧 AJUSTE ADAPTATIVO DE TRACKER")
        print(f"{'='*60}")
        print(f"FPS del video: {fps:.2f}")
        print(f"Velocidad de movimiento detectada: {motion_speed:.2f}")
        print(f"Ajuste de velocidad: {speed_setting}")
        if speed_setting == "auto":
            print(f"🤖 DETECCIÓN AUTOMÁTICA: Video {auto_category}")
            print(f"   (basado en análisis de movimiento visual)")
        else:
            print(f"⚙️  MODO MANUAL: {auto_category}")
        print(f"Multiplicador aplicado: {fps_ratio:.2f}x")
        print(f"\nParámetros ajustados:")
        print(f"  max_age: {base_max_age} → {params['max_age']} frames")
        print(f"  Persistencia temporal: {persistence_seconds:.2f} segundos")
        print(f"  min_hits: {base_min_hits} → {params['min_hits']} frames")
        print(f"  iou_threshold: {base_iou_threshold:.2f} → {params['iou_threshold']:.2f}")
        print(f"{'='*60}\n")
        
        return params
    
    def analyze_video_motion_speed(self):
        """
        Analiza la velocidad de movimiento visual del video
        mediante muestreo de frames (usa caché si está disponible)
        
        Returns:
            float: Score de velocidad de movimiento (0-100+)
        """
        # Usar caché si está disponible
        if self.cached_motion_speed is not None:
            return self.cached_motion_speed
        
        if not self.video_player or not self.video_player.cap:
            return 20.0  # Default: velocidad normal
        
        print(f"\n🔍 Analizando velocidad de movimiento del video...")
        
        cap = self.video_player.cap
        total_frames = self.video_player.total_frames
        
        # Guardar posición actual
        current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        
        # Muestrear 8 puntos distribuidos en el video
        sample_points = [int(total_frames * i / 9) for i in range(1, 9)]
        motion_scores = []
        prev_frame = None
        
        for frame_num in sample_points[:6]:  # Solo primeros 6 para rapidez
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            
            if not ret:
                continue
            
            # Reducir resolución para análisis rápido
            h, w = frame.shape[:2]
            small_frame = cv2.resize(frame, (w//4, h//4))
            gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
            
            if prev_frame is not None:
                # Calcular diferencia de frames consecutivos
                diff = cv2.absdiff(gray, prev_frame)
                motion_score = np.mean(diff)
                motion_scores.append(motion_score)
            
            prev_frame = gray.copy()
        
        # Restaurar posición original
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)
        
        if motion_scores:
            avg_motion = np.mean(motion_scores)
            print(f"   Velocidad de movimiento: {avg_motion:.2f}")
            print(f"   {'Muy acelerado' if avg_motion > 60 else 'Acelerado' if avg_motion > 40 else 'Moderado' if avg_motion > 25 else 'Normal'}")
            return avg_motion
        else:
            print(f"   No se pudo analizar, usando velocidad normal por defecto")
            return 20.0  # Default
    
    def _quick_motion_analysis(self):
        """
        Análisis rápido de velocidad al cargar el video
        Usa solo 3 puntos de muestreo para ser más rápido
        """
        if not self.video_player or not self.video_player.cap:
            return 20.0
        
        print(f"\n🔍 Analizando velocidad del video...")
        
        cap = self.video_player.cap
        total_frames = self.video_player.total_frames
        current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        
        # Solo 3 muestras para análisis rápido
        sample_points = [
            int(total_frames * 0.2),  # 20%
            int(total_frames * 0.5),  # 50%
            int(total_frames * 0.8)   # 80%
        ]
        
        motion_scores = []
        prev_frame = None
        
        for frame_num in sample_points:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            
            if not ret:
                continue
            
            h, w = frame.shape[:2]
            small_frame = cv2.resize(frame, (w//4, h//4))
            gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
            
            if prev_frame is not None:
                diff = cv2.absdiff(gray, prev_frame)
                motion_score = np.mean(diff)
                motion_scores.append(motion_score)
            
            prev_frame = gray.copy()
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)
        
        if motion_scores:
            avg_motion = np.mean(motion_scores)
            
            # Clasificar
            if avg_motion > 60:
                category = "MUY ACELERADO (4x)"
            elif avg_motion > 40:
                category = "BASTANTE ACELERADO (2.5x)"
            elif avg_motion > 25:
                category = "LIGERAMENTE ACELERADO (1.5x)"
            else:
                category = "NORMAL (1x)"
            
            print(f"   Velocidad detectada: {avg_motion:.2f} - {category}")
            print(f"   Los parámetros del tracker se ajustarán automáticamente ✅\n")
            
            return avg_motion
        else:
            return 20.0
    
    def select_video(self):
        """Selecciona un video"""
        file_path = filedialog.askopenfilename(
            title="Seleccionar video",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv"), ("Todos", "*.*")]
        )
        
        if file_path:
            self.video_path = file_path
            filename = Path(file_path).name
            self.video_entry.configure(state="normal")
            self.video_entry.delete(0, "end")
            self.video_entry.insert(0, filename)
            self.video_entry.configure(state="readonly")
            
            # Inicializar player
            if self.video_player:
                self.video_player.release()
            self.video_player = VideoPlayer(file_path)
            
            # Analizar velocidad del video automáticamente
            self.cached_motion_speed = self._quick_motion_analysis()
            
            # Mostrar primer frame
            self.show_first_frame()
            
            # Actualizar timeline
            self.timeline_slider.configure(to=self.video_player.total_frames - 1)
    
    def show_first_frame(self):
        """Muestra el primer frame"""
        if not self.video_player:
            return
        
        ret, frame = self.video_player.get_frame(0)
        if ret:
            self.display_frame(frame, [])
    
    def start_checkpoint_mode(self):
        """Inicia/desactiva modo de agregar checkpoints (modo persistente)"""
        if not self.video_player:
            messagebox.showwarning("Advertencia", "Carga un video primero")
            return
        
        # Toggle modo checkpoint
        self.checkpoint_mode = not self.checkpoint_mode
        
        if self.checkpoint_mode:
            # Activar modo checkpoint PERSISTENTE
            self.temp_checkpoint_points = []
            self.checkpoint_info.configure(
                text="🎯 MODO CHECKPOINT ACTIVO - Click 2 puntos para cada línea | Total: 0",
                text_color=("#00FF00", "#00FF00")
            )
            self.add_checkpoint_btn.configure(
                text="❌ Desactivar Modo",
                fg_color="#DC143C"
            )
            print("🎯 Modo checkpoint activado - Dibuja todas las líneas que necesites")
        else:
            # Desactivar modo checkpoint
            self.temp_checkpoint_points = []
            self.checkpoint_info.configure(
                text="✓ Modo checkpoint desactivado",
                text_color=("gray70", "gray30")
            )
            self.add_checkpoint_btn.configure(
                text="➕ Activar Modo Checkpoints",
                fg_color=("#1f538d", "#1f538d")
            )
            print(f"✓ Modo checkpoint desactivado - Total creados: {len(self.checkpoints)}")
            
            # Limpiar mensaje después de 3 segundos
            self.after(3000, lambda: self.checkpoint_info.configure(text=""))
            
            # Redibujar para quitar puntos temporales
            if self.current_display_frame is not None:
                self.display_frame(self.current_display_frame, [])
    
    def on_canvas_click(self, event):
        """Maneja click izquierdo en el canvas"""
        if not self.last_frame_size:
            return
        
        if not hasattr(self, 'canvas_scale'):
            return
        
        img_w, img_h = self.last_frame_size
        
        # Convertir coordenadas del canvas a coordenadas del frame original
        orig_x = (event.x - self.canvas_offset_x) / self.canvas_scale
        orig_y = (event.y - self.canvas_offset_y) / self.canvas_scale
        
        # Validar que el click está dentro de la imagen
        if orig_x < 0 or orig_x >= img_w or orig_y < 0 or orig_y >= img_h:
            return
        
        # Redondear a coordenadas enteras
        orig_x = int(round(orig_x))
        orig_y = int(round(orig_y))
        orig_x = max(0, min(orig_x, img_w - 1))
        orig_y = max(0, min(orig_y, img_h - 1))
        
        # Manejar según modo
        if self.intersection_mode:
            self.intersection_editor.handle_mouse_down((orig_x, orig_y), button='left')
            if self.current_display_frame is not None:
                self.display_frame(self.current_display_frame, [])
        
        elif self.checkpoint_mode:
            # Modo checkpoint legacy
            self.temp_checkpoint_points.append((orig_x, orig_y))
            print(f"✓ Punto {len(self.temp_checkpoint_points)}: ({orig_x}, {orig_y})")
            
            if len(self.temp_checkpoint_points) == 1:
                self.checkpoint_info.configure(
                    text=f"🎯 Punto 1 marcado - Click punto 2 | Total: {len(self.checkpoints)}"
                )
            
            if self.current_display_frame is not None:
                self.display_frame(self.current_display_frame, [])
            
            if len(self.temp_checkpoint_points) == 2:
                self.create_checkpoint()
    
    def on_canvas_right_click(self, event):
        """Maneja click derecho en el canvas"""
        if not self.last_frame_size:
            return
        
        if not hasattr(self, 'canvas_scale'):
            return
        
        img_w, img_h = self.last_frame_size
        
        # Convertir coordenadas
        orig_x = (event.x - self.canvas_offset_x) / self.canvas_scale
        orig_y = (event.y - self.canvas_offset_y) / self.canvas_scale
        
        if orig_x < 0 or orig_x >= img_w or orig_y < 0 or orig_y >= img_h:
            return
        
        orig_x = int(round(orig_x))
        orig_y = int(round(orig_y))
        orig_x = max(0, min(orig_x, img_w - 1))
        orig_y = max(0, min(orig_y, img_h - 1))
        
        # Manejar según modo
        if self.intersection_mode:
            self.intersection_editor.handle_mouse_down((orig_x, orig_y), button='right')
            if self.current_display_frame is not None:
                self.display_frame(self.current_display_frame, [])
    
    def on_canvas_release(self, event):
        """Maneja liberación del botón del mouse"""
        if not self.last_frame_size:
            return
        
        if not hasattr(self, 'canvas_scale'):
            return
        
        img_w, img_h = self.last_frame_size
        
        # Convertir coordenadas
        orig_x = (event.x - self.canvas_offset_x) / self.canvas_scale
        orig_y = (event.y - self.canvas_offset_y) / self.canvas_scale
        
        if orig_x < 0 or orig_x >= img_w or orig_y < 0 or orig_y >= img_h:
            return
        
        orig_x = int(round(orig_x))
        orig_y = int(round(orig_y))
        orig_x = max(0, min(orig_x, img_w - 1))
        orig_y = max(0, min(orig_y, img_h - 1))
        
        if self.intersection_mode:
            self.intersection_editor.handle_mouse_up((orig_x, orig_y))
    
    def on_mouse_move(self, event):
        """Actualiza cursor según modo y maneja interacciones"""
        if not self.last_frame_size:
            return
        
        img_w, img_h = self.last_frame_size
        
        # Convertir coordenadas
        orig_x = (event.x - self.canvas_offset_x) / self.canvas_scale
        orig_y = (event.y - self.canvas_offset_y) / self.canvas_scale
        
        if orig_x < 0 or orig_x >= img_w or orig_y < 0 or orig_y >= img_h:
            return
        
        orig_x = int(round(orig_x))
        orig_y = int(round(orig_y))
        orig_x = max(0, min(orig_x, img_w - 1))
        orig_y = max(0, min(orig_y, img_h - 1))
        
        if self.intersection_mode:
            self.intersection_editor.handle_mouse_move((orig_x, orig_y))
            # Cambiar cursor a hand si está sobre vértice
            if self.intersection_editor.hover_vertex_idx is not None or self.intersection_editor.dragging_vertex_idx is not None:
                self.video_canvas.config(cursor="hand2")
            else:
                self.video_canvas.config(cursor="crosshair")
        elif self.checkpoint_mode:
            self.video_canvas.config(cursor="crosshair")
        else:
            self.video_canvas.config(cursor="")
    
    def cancel_checkpoint_mode(self):
        """Cancela el modo checkpoint si está activo"""
        if self.checkpoint_mode:
            self.checkpoint_mode = False
            self.temp_checkpoint_points = []
            self.checkpoint_info.configure(
                text="❌ Modo checkpoint cancelado",
                text_color=("gray70", "gray30")
            )
            self.add_checkpoint_btn.configure(
                text="➕ Agregar Checkpoint",
                fg_color=("#1f538d", "#1f538d")
            )
            print("❌ Modo checkpoint cancelado")
            
            # Limpiar mensaje después de 2 segundos
            self.after(2000, lambda: self.checkpoint_info.configure(text=""))
            
            # Redibujar sin puntos temporales
            if self.current_display_frame is not None:
                self.display_frame(self.current_display_frame, [])
    
    def cancel_modes(self):
        """Cancela todos los modos activos"""
        if self.intersection_mode:
            self.intersection_mode = False
            self.intersection_editor.set_mode('none')
            self.checkpoint_info.configure(text="")
        elif self.checkpoint_mode:
            self.cancel_checkpoint_mode()
        
        if self.current_display_frame is not None:
            self.display_frame(self.current_display_frame, [])
    
    def add_vertex_to_intersection(self):
        """Agrega un vértice a la intersección actual (tecla A)"""
        if self.intersection_mode and self.intersection_editor.current_intersection:
            # En modo edición, permite agregar vértices haciendo click
            self.checkpoint_info.configure(
                text="➕ Click para agregar vértice",
                text_color=("#00FF00", "#00FF00")
            )
            self.intersection_editor.set_mode('edit')
    
    def delete_last_vertex_from_intersection(self):
        """Elimina el último vértice de la intersección actual (tecla D)"""
        if self.intersection_mode and self.intersection_editor.current_intersection:
            intersection = self.intersection_editor.current_intersection
            if len(intersection.vertices) > 3:
                intersection.vertices.pop()
                print(f"✓ Vértice eliminado. Total: {len(intersection.vertices)}")
                self.checkpoint_info.configure(
                    text=f"🧹 Vértice eliminado. Total: {len(intersection.vertices)}",
                    text_color=("gray70", "gray30")
                )
                self.after(2000, lambda: self.checkpoint_info.configure(text=""))
                if self.current_display_frame is not None:
                    self.display_frame(self.current_display_frame, [])
            else:
                messagebox.showwarning("Advertencia", "Mínimo 3 vértices requeridos")
    
    def create_checkpoint(self):
        """Crea un nuevo checkpoint con diálogo para nombrar"""
        if len(self.temp_checkpoint_points) != 2:
            return
        
        # Diálogo simple para nombre (usar el nombre de la calle real, ej. "Av. Independencia",
        # ya que este nombre queda anotado como Calle_Origen / Calle_Destino en la exportación)
        from tkinter import simpledialog
        name = simpledialog.askstring(
            "Nombre del Checkpoint / Calle",
            f"Nombre de la calle para el checkpoint {len(self.checkpoints) + 1}\n"
            f"(ej: 'Av. Independencia', 'Calle Uno'):",
            initialvalue=f"Checkpoint_{len(self.checkpoints) + 1}"
        )
        
        if not name:  # Usuario canceló
            name = f"Checkpoint_{len(self.checkpoints) + 1}"
        
        # Color amarillo brillante para mejor visibilidad
        color = (0, 255, 255)
        
        checkpoint = CheckpointLine(
            name,
            self.temp_checkpoint_points[0],
            self.temp_checkpoint_points[1],
            color
        )
        
        self.checkpoints.append(checkpoint)
        self.update_checkpoint_list()
        
        print(f"✅ Checkpoint '{name}' creado: {self.temp_checkpoint_points[0]} -> {self.temp_checkpoint_points[1]}")
        
        # MANTENER modo activo - solo limpiar puntos temporales
        self.temp_checkpoint_points = []
        self.checkpoint_info.configure(
            text=f"✅ '{name}' creado - Click 2 puntos para el siguiente | Total: {len(self.checkpoints)}",
            text_color=("#00FF00", "#00FF00")
        )
        
        # Mensaje temporal de confirmación
        self.after(2000, lambda: self.checkpoint_info.configure(
            text=f"🎯 MODO CHECKPOINT ACTIVO - Click 2 puntos para cada línea | Total: {len(self.checkpoints)}"
        ) if self.checkpoint_mode else None)
        
        # Limpiar mensaje después de 3 segundos
        self.after(3000, lambda: self.checkpoint_info.configure(text=""))
        
        # Redibujar frame con checkpoint
        if self.current_display_frame is not None:
            self.display_frame(self.current_display_frame, [])

    def _suspend_checkpoint_mode(self):
        """Suspende el modo checkpoint sin perder puntos temporales (por reproducción)."""
        if self.checkpoint_mode:
            self.checkpoint_mode = False
            self.add_checkpoint_btn.configure(
                text="➕ Activar Modo Checkpoints",
                fg_color=("#1f538d", "#1f538d")
            )
            self.checkpoint_info.configure(
                text="⏸ Modo checkpoint suspendido (reproducción)",
                text_color=("gray70", "gray30")
            )
            print("⏸ Modo checkpoint suspendido por reproducción")
            # No limpiar self.temp_checkpoint_points: permitimos reanudar creación
            if self.current_display_frame is not None:
                self.display_frame(self.current_display_frame, [])
            self._checkpoint_was_active_before_play = True

    def _restore_checkpoint_mode(self):
        """Restaura el modo checkpoint tras pausa si estaba activo antes del play."""
        if not self.checkpoint_mode:
            self.checkpoint_mode = True
            self.add_checkpoint_btn.configure(
                text="❌ Desactivar Modo",
                fg_color="#DC143C"
            )
            self.checkpoint_info.configure(
                text="🎯 MODO CHECKPOINT ACTIVO - Click 2 puntos para cada línea | Total: {0}".format(len(self.checkpoints)),
                text_color=("#00FF00", "#00FF00")
            )
            print("▶ Modo checkpoint restaurado tras pausa")
            if self.current_display_frame is not None:
                self.display_frame(self.current_display_frame, [])
            self._checkpoint_was_active_before_play = False
    
    def update_checkpoint_list(self):
        """Actualiza la lista de checkpoints - nuevo diseño sidebar"""
        # Clear existing widgets
        for widget in self.checkpoint_list_frame.winfo_children():
            widget.destroy()

        COLORS = ["#10b981", "#3b82f6", "#f59e0b", "#ef4444", "#8b5cf6"]
        BORDER = "#334155"

        if not self.checkpoints:
            import customtkinter as _ctk
            self._cp_empty_label = _ctk.CTkLabel(
                self.checkpoint_list_frame,
                text="Sin checkpoints definidos",
                font=_ctk.CTkFont(size=10),
                text_color="#64748b"
            )
            self._cp_empty_label.grid(row=0, column=0, pady=20)
        else:
            import customtkinter as _ctk
            for i, cp in enumerate(self.checkpoints):
                color = COLORS[i % len(COLORS)]
                row_f = _ctk.CTkFrame(
                    self.checkpoint_list_frame,
                    fg_color="#1e293b",
                    border_width=1, border_color=BORDER,
                    corner_radius=6, height=32
                )
                row_f.grid(row=i, column=0, sticky="ew", pady=2)
                row_f.grid_columnconfigure(1, weight=1)
                row_f.grid_propagate(False)

                # Dot
                _ctk.CTkLabel(row_f, text="●", font=_ctk.CTkFont(size=8),
                              text_color=color, width=16).grid(row=0, column=0, padx=(8, 4), pady=6)
                # Name
                _ctk.CTkLabel(row_f, text=cp.name,
                              font=_ctk.CTkFont(size=10, weight="bold"),
                              text_color="#e2e8f0",
                              anchor="w").grid(row=0, column=1, sticky="ew", pady=6)
                # Tag
                _ctk.CTkLabel(row_f, text=f"L{i+1}",
                              font=_ctk.CTkFont(size=8, weight="bold"),
                              fg_color="#334155", corner_radius=3,
                              text_color="#64748b",
                              width=24, height=16).grid(row=0, column=2, padx=8, pady=6)
    
    def clear_checkpoints(self):
        """Elimina el último checkpoint creado (acción de limpieza)."""
        if not self.checkpoints:
            messagebox.showinfo("Info", "No hay checkpoints para eliminar")
            return

        last = self.checkpoints.pop()
        self.update_checkpoint_list()
        if hasattr(self, 'current_display_frame'):
            self.display_frame(self.current_display_frame, [])

        self.checkpoint_info.configure(
            text=f"🧹 Último checkpoint '{last.name}' eliminado",
            text_color=("gray70", "gray30")
        )
        # Mensaje temporal
        self.after(2500, lambda: self.checkpoint_info.configure(text=""))
    
    # ========== MÉTODOS PARA INTERSECCIONES DE CAMINOS ==========
    
    def start_intersection_mode(self):
        """Inicia/desactiva modo de crear intersecciones de caminos."""
        if not self.video_player:
            messagebox.showwarning("Advertencia", "Carga un video primero")
            return
        
        self.intersection_mode = not self.intersection_mode
        
        if self.intersection_mode:
            # Desactivar checkpoint mode si estaba activo
            if self.checkpoint_mode:
                self.checkpoint_mode = False
                self.add_checkpoint_btn.configure(
                    text="➕ Agregar Checkpoint",
                    fg_color=("#1f538d", "#1f538d")
                )
            
            self.intersection_editor.reset_vertices()
            self.intersection_editor.set_mode('vertex')
            self.checkpoint_info.configure(
                text="🛣️ MODO INTERSECCIÓN - Click para crear cuadrado base | Click derecho para terminar",
                text_color=("#FFD700", "#FFD700")
            )
            print("🛣️ Modo intersección activado")
            print("  1. Click una vez para crear un cuadrado base (punto inicial)")
            print("  2. Arrastra vértices para ajustar la perspectiva")
            print("  3. Click para agregar más vértices | Click derecho para terminar")
            print("  4. Tecla A: agregar vértice | Tecla D: eliminar vértice")
        else:
            self.intersection_editor.set_mode('none')
            self.checkpoint_info.configure(text="")
            print("✓ Modo intersección desactivado")
            if self.intersection_editor.current_intersection:
                stats = self.intersection_editor.current_intersection.get_statistics()
                print(f"✓ Intersección guardada: {stats['total_vertices']} vértices, {stats['total_roads']} vías")
        
        if self.current_display_frame is not None:
            self.display_frame(self.current_display_frame, [])
    
    def add_road_to_intersection(self, intersection_idx: int, road_name: str, 
                                road_type: str, start_pos: Tuple, end_pos: Tuple):
        """Agrega una vía (calle) a una intersección."""
        if not (0 <= intersection_idx < len(self.intersections)):
            messagebox.showerror("Error", "Intersección no válida")
            return
        
        intersection = self.intersections[intersection_idx]
        color = (0, 255, 0) if road_type == 'entrada' else (0, 0, 255)
        intersection.add_road(road_name, road_type, start_pos, end_pos, color=color)
        print(f"✓ Vía '{road_name}' ({road_type}) añadida a intersección")
    
    def remove_road_from_intersection(self, intersection_idx: int, road_name: str) -> bool:
        """Elimina una vía de una intersección."""
        if not (0 <= intersection_idx < len(self.intersections)):
            return False
        
        if self.intersections[intersection_idx].remove_road(road_name):
            print(f"✓ Vía '{road_name}' eliminada")
            return True
        return False
    
    def delete_intersection(self, intersection_idx: int) -> bool:
        """Elimina una intersección completa."""
        if not (0 <= intersection_idx < len(self.intersections)):
            return False
        
        deleted = self.intersections.pop(intersection_idx)
        print(f"✓ Intersección '{deleted.name}' eliminada")
        return True
    
    def get_intersections_summary(self) -> str:
        """Obtiene resumen de intersecciones creadas."""
        if not self.intersections:
            return "No hay intersecciones"
        
        summary = f"Total: {len(self.intersections)} intersecciones\n"
        for i, inter in enumerate(self.intersections):
            stats = inter.get_statistics()
            summary += f"\n{i+1}. {stats['name']} ({stats['total_vertices']} vértices, {stats['total_roads']} vías)"
        return summary
    
    def register_vehicle_annotation(self, vehicle_id):
        """
        Registra la anotación completa de un vehículo (categoría, nivel de
        confianza, orden de llegada, calle de origen y calle de destino, y el
        detalle de cada cruce) apenas termina su recorrido.

        Escribe una fila al CSV en tiempo real (rápido, no relee el archivo) y
        guarda el registro en memoria para armar el Excel final con todas las
        hojas (Resumen_Vehiculos, Detalle_Cruces, Estadisticas_Por_Calle).
        """
        if vehicle_id not in self.vehicle_journeys:
            return

        journey = self.vehicle_journeys[vehicle_id]
        if not journey:
            return

        arrival_order = self.vehicle_arrival_order.get(vehicle_id)
        fps = self.video_player.fps if self.video_player else 15.0

        record = build_vehicle_annotation(vehicle_id, journey, arrival_order, fps)
        detail_rows = build_crossing_detail_rows(vehicle_id, journey, arrival_order, fps)

        self.completed_vehicle_records.append(record)
        self.crossing_detail_rows.extend(detail_rows)

        if self.journey_csv_writer:
            self.journey_csv_writer.write_record(record)

        print(f"✍️  Vehículo #{vehicle_id} anotado ({record['Categoria']}, "
              f"orden #{arrival_order}, confianza {record['Nivel_Confianza']}): "
              f"{record['Calle_Origen']} → {record['Calle_Destino']}")
    
    def start_processing(self):
        """Inicia procesamiento"""
        if not self.video_path:
            messagebox.showwarning("Advertencia", "Seleccione un video primero")
            return
        
        # Confirmar procesamiento completo
        if self.video_player:
            total_frames = self.video_player.total_frames
            fps = self.video_player.fps
            duration_sec = total_frames / fps
            duration_min = int(duration_sec / 60)
            duration_sec_rem = int(duration_sec % 60)
            
            # Detectar si es un time-lapse
            is_timelapse = fps > 60  # Videos normales: 24-60 fps, time-lapse: 120+ fps
            timelapse_info = ""
            if is_timelapse:
                timelapse_info = f"\n\n⚠️ TIME-LAPSE DETECTADO (FPS: {fps:.0f})\nParámetros ajustados automáticamente"
            
            msg = (
                f"Se procesará el video completo:\n\n"
                f"📊 Total de frames: {total_frames:,}\n"
                f"⏱️ Duración: {duration_min}m {duration_sec_rem}s\n"
                f"🎬 FPS: {fps:.2f}{timelapse_info}\n\n"
                f"¿Desea continuar?"
            )
            
            if not messagebox.askyesno("Confirmar Procesamiento", msg):
                return
        
        # Calcular parámetros adaptativos según FPS
        tracker_params = self.calculate_adaptive_tracker_params(self.video_player.fps)
        
        # Inicializar detector con parámetros adaptativos
        self.detector = VehicleDetector(
            conf_threshold=self.conf_var.get(),
            tracker_type=self.tracker_var.get().split(' ')[0],
            config=self.config_data,
            fps=self.video_player.fps,  # Pasar FPS al detector
            tracker_params=tracker_params  # Parámetros calculados
        )
        
        # UI
        self.processing = False
        self.is_paused = False
        self.process_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.pause_btn.configure(state="normal")
        self.progress_bar.set(0)
        self.previous_positions = {}
        
        # Resetear checkpoints
        for cp in self.checkpoints:
            cp.crossings = {}
        
        # Iniciar CSV y Excel en tiempo real
        from datetime import datetime
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # CSV para tracking básico
        csv_path = ROOT_DIR / 'data' / 'results' / f'tracking_realtime_{timestamp}.csv'
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        
        from src.export.excel_exporter import RealtimeCSVWriter
        self.realtime_csv_writer = RealtimeCSVWriter(str(csv_path))
        if not self.realtime_csv_writer.open():
            print("⚠️  No se pudo iniciar CSV en tiempo real, continuando sin él")
            self.realtime_csv_writer = None
        
        # CSV de anotaciones en tiempo real (categoría, confianza, orden de llegada,
        # calle de origen/destino) - se escribe una fila apenas un vehículo sale de pantalla
        self.journey_csv_path = ROOT_DIR / 'exports' / f'anotaciones_{timestamp}.csv'
        self.journey_csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.journey_csv_writer = JourneyCSVWriter(str(self.journey_csv_path))
        if not self.journey_csv_writer.open():
            print("⚠️  No se pudo iniciar CSV de anotaciones, continuando sin él")
            self.journey_csv_writer = None

        self.vehicles_written_to_excel = set()  # Track de vehículos ya anotados
        self.vehicle_arrival_order = {}
        self.next_arrival_order = 1
        self.completed_vehicle_records = []
        self.crossing_detail_rows = []
        
        # Thread - siempre procesa todos los frames (max_frames=None)
        self.processing = True
        self.processing_thread = threading.Thread(
            target=self.process_video,
            args=(None,),  # None = procesar todo el video
            daemon=True
        )
        self.processing_thread.start()
    
    def process_video(self, max_frames=None):
        """Procesa el video - max_frames siempre es None (procesa todo)"""
        try:
            # Reiniciar player
            if self.video_player:
                self.video_player.release()
            self.video_player = VideoPlayer(self.video_path)
            
            total_frames = self.video_player.total_frames
            
            # Log inicial
            print(f"\n{'='*60}")
            print(f"🚗 INICIANDO PROCESAMIENTO DE VIDEO COMPLETO")
            print(f"{'='*60}")
            print(f"Video: {Path(self.video_path).name}")
            print(f"Total frames: {total_frames:,}")
            print(f"FPS: {self.video_player.fps:.2f}")
            
            # Mostrar si es time-lapse
            if self.video_player.fps > 60:
                print(f"\n⚠️  TIME-LAPSE DETECTADO")
                print(f"   Parámetros del tracker ajustados automáticamente")
                print(f"   para manejar alta tasa de frames")
            
            print(f"Duración: {total_frames/self.video_player.fps:.2f} segundos")
            print(f"Tracker: {self.detector.tracker_type}")
            print(f"Confianza: {self.detector.conf_threshold}")
            print(f"Checkpoints: {len(self.checkpoints)}")
            print(f"{'='*60}\n")
            
            frame_idx = 0
            start_time = time.time()
            last_log_time = start_time
            
            while self.processing and frame_idx < total_frames:
                # Manejar pausa
                while self.is_paused and self.processing:
                    time.sleep(0.1)
                
                if not self.processing:
                    break
                
                ret, frame = self.video_player.get_frame()
                if not ret:
                    break
                
                frame_idx += 1
                
                # Detectar y trackear (pasar frame para BoT-SORT)
                detections = self.detector.detect_vehicles(frame)
                tracks = self.detector.track_vehicles(detections, frame)
                
                # Actualizar historial (esto también verifica movimiento)
                self.detector.update_history(frame_idx, tracks)
                
                # Filtrar tracks estáticos (vehículos estacionados)
                tracks = self.detector.filter_static_tracks(tracks)
                
                # Escribir al CSV en tiempo real
                if self.realtime_csv_writer:
                    self.realtime_csv_writer.write_tracks(frame_idx, tracks)
                
                # Visualizar detecciones cada 500 frames (reducido para optimización)
                if frame_idx % 500 == 0 and len(detections) > 0:
                    static_count = len(self.detector.static_tracks)
                    print(f"   📊 Frame {frame_idx}: {len(detections)} detecciones -> {len(tracks)} tracks activos | {static_count} estáticos descartados")
                
                # Verificar checkpoints
                total_entries = 0
                total_exits = 0
                
                # IDs activos en este frame
                current_active_ids = set()
                
                for track in tracks:
                    tid = track.get('track_id')
                    if tid is None:
                        continue
                    
                    current_active_ids.add(tid)
                    
                    bbox = track.get('bbox')
                    cx = (bbox[0] + bbox[2]) / 2
                    cy = (bbox[1] + bbox[3]) / 2
                    curr_pos = (cx, cy)
                    
                    prev_pos = self.previous_positions.get(tid)
                    
                    # Verificar cada checkpoint
                    for cp in self.checkpoints:
                        direction = cp.check_crossing(tid, prev_pos, curr_pos, frame_idx)
                        if direction:
                            # Registrar en el journey del vehículo
                            if tid not in self.vehicle_journeys:
                                self.vehicle_journeys[tid] = []

                            # Asignar orden de llegada la primera vez que este vehículo cruza algo
                            if tid not in self.vehicle_arrival_order:
                                self.vehicle_arrival_order[tid] = self.next_arrival_order
                                self.next_arrival_order += 1
                            
                            # Obtener clase del vehículo
                            vehicle_class = track.get('class')
                            vehicle_class_name = VEHICLE_CLASSES.get(vehicle_class, 'unknown')
                            
                            # Calcular timestamp en segundos
                            timestamp_seconds = frame_idx / self.detector.fps if self.detector and hasattr(self.detector, 'fps') else 0
                            
                            self.vehicle_journeys[tid].append({
                                'checkpoint': cp.name,
                                'direction': direction,
                                'frame': frame_idx,
                                'timestamp': timestamp_seconds,
                                'position': curr_pos,
                                'vehicle_class': vehicle_class_name,
                                'confidence': track.get('confidence', 0.0)
                            })
                            
                            # Log solo cada 10 cruces para reducir output
                            if len(cp.crossings) % 10 == 0:
                                print(f"✓ Vehículo {tid} ({vehicle_class_name}) cruzó {cp.name} - {direction} (frame {frame_idx}, {timestamp_seconds:.2f}s)")
                    
                    # ⭐ NUEVA: Verificar cada intersección
                    if prev_pos:  # Solo si tenemos posición anterior
                        for intersection in self.intersections:
                            road_crossed = intersection.check_crossing(tid, prev_pos, curr_pos, frame_idx)
                            if road_crossed:
                                # Registrar en el journey del vehículo
                                if tid not in self.vehicle_journeys:
                                    self.vehicle_journeys[tid] = []

                                # Asignar orden de llegada la primera vez que este vehículo cruza algo
                                if tid not in self.vehicle_arrival_order:
                                    self.vehicle_arrival_order[tid] = self.next_arrival_order
                                    self.next_arrival_order += 1

                                # Obtener tipo de vía (entrada/salida) definido al crear la calle
                                road_info = intersection.get_road_by_name(road_crossed)
                                road_type = road_info.get('type', '') if road_info else ''
                                
                                # Obtener clase del vehículo
                                vehicle_class = track.get('class')
                                vehicle_class_name = VEHICLE_CLASSES.get(vehicle_class, 'unknown')
                                
                                # Calcular timestamp en segundos
                                timestamp_seconds = frame_idx / self.detector.fps if self.detector and hasattr(self.detector, 'fps') else 0
                                
                                self.vehicle_journeys[tid].append({
                                    'intersection': intersection.name,
                                    'road': road_crossed,
                                    'road_type': road_type,
                                    'frame': frame_idx,
                                    'timestamp': timestamp_seconds,
                                    'position': curr_pos,
                                    'vehicle_class': vehicle_class_name,
                                    'confidence': track.get('confidence', 0.0)
                                })
                                
                                # Log para visibilidad
                                print(f"🔄 Vehículo {tid} ({vehicle_class_name}) cruzó {intersection.name} - vía {road_crossed} (frame {frame_idx}, {timestamp_seconds:.2f}s)")
                    
                    self.previous_positions[tid] = curr_pos
                
                # Detectar vehículos que salieron de circulación y escribir a Excel
                previous_ids = set(self.previous_positions.keys())
                disappeared_ids = previous_ids - current_active_ids
                
                for disappeared_id in disappeared_ids:
                    # Solo escribir si tiene journey y no se ha escrito antes
                    if disappeared_id in self.vehicle_journeys and disappeared_id not in self.vehicles_written_to_excel:
                        self.register_vehicle_annotation(disappeared_id)
                        self.vehicles_written_to_excel.add(disappeared_id)
                        # Liberar memoria del journey (ya está en Excel)
                        del self.vehicle_journeys[disappeared_id]
                
                # Limpiar posiciones de vehículos desaparecidos
                for disappeared_id in disappeared_ids:
                    if disappeared_id in self.previous_positions:
                        del self.previous_positions[disappeared_id]
                
                # Contar cruces
                for cp in self.checkpoints:
                    for tid, info in cp.crossings.items():
                        if info['direction'] == 'entrada':
                            total_entries += 1
                        elif info['direction'] == 'salida':
                            total_exits += 1
                
                # Dibujar y actualizar UI solo cada 5 frames (optimización)
                if frame_idx % 5 == 0:
                    annotated_frame = self.detector.draw_tracks(frame, tracks)
                    annotated_frame = self.draw_checkpoints(annotated_frame)
                    self.after(0, lambda f=annotated_frame, t=tracks: self.display_frame(f, t))
                
                # Actualizar tabla de seguimiento cada 30 frames (OPTIMIZADO - menos frecuente)
                if frame_idx % 30 == 0:
                    self.after(0, lambda t=tracks, idx=frame_idx: self.update_tracking_table(t, idx))
                
                # Actualizar barra de progreso cada 10 frames
                if frame_idx % 10 == 0:
                    progress = frame_idx / total_frames
                    self.after(0, lambda p=progress, c=frame_idx, total=total_frames: 
                              self.update_progress(p, c, total))
                
                # Estadísticas cada 30 frames (optimización)
                if frame_idx % 30 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_idx / elapsed if elapsed > 0 else 0
                    stats = self.detector.get_statistics()
                    stats['current_tracks'] = len(tracks)
                    stats['processing_fps'] = fps
                    stats['total_entries'] = total_entries
                    stats['total_exits'] = total_exits
                    self.after(0, lambda s=stats: self.update_statistics(s))
                
                # Actualizar timeline cada 10 frames
                if frame_idx % 10 == 0:
                    self.after(0, lambda idx=frame_idx: self.timeline_slider.set(idx))
                
                # Log cada 100 frames
                if frame_idx % 100 == 0 or time.time() - last_log_time > 5:
                    percent = (frame_idx / total_frames) * 100
                    eta_seconds = (total_frames - frame_idx) / fps if fps > 0 else 0
                    print(f"[{frame_idx:,}/{total_frames:,}] {percent:.1f}% | "
                          f"FPS: {fps:.1f} | Vehículos: {stats['total_vehicles']} | "
                          f"ETA: {int(eta_seconds)}s")
                    last_log_time = time.time()
                
                # Ceder brevemente al hilo de la GUI solo de forma periódica.
                # Antes se hacía sleep(0.001) en TODOS los frames, lo que en un
                # video de 10.000 frames añadía ~10s de espera pura sin ningún beneficio.
                if frame_idx % 20 == 0:
                    time.sleep(0.001)
            
            # Log final
            elapsed = time.time() - start_time
            
            # Cerrar CSV en tiempo real
            if self.realtime_csv_writer:
                self.realtime_csv_writer.close()
                self.realtime_csv_writer = None

            # Anotar los vehículos que seguían en pantalla al terminar el video
            # (antes se perdían: nunca "desaparecían" y por lo tanto nunca se
            # escribían al Excel/CSV de anotación)
            for remaining_id in list(self.vehicle_journeys.keys()):
                if remaining_id not in self.vehicles_written_to_excel:
                    self.register_vehicle_annotation(remaining_id)
                    self.vehicles_written_to_excel.add(remaining_id)

            # Cerrar CSV de anotaciones
            if self.journey_csv_writer:
                self.journey_csv_writer.close()
                self.journey_csv_writer = None
            
            print(f"\n{'='*60}")
            print(f"✓ PROCESAMIENTO COMPLETADO")
            print(f"{'='*60}")
            print(f"Frames procesados: {frame_idx:,}")
            print(f"Tiempo total: {elapsed:.2f} segundos")
            print(f"FPS promedio: {frame_idx/elapsed:.2f}")
            print(f"Vehículos detectados: {self.detector.get_statistics()['total_vehicles']}")
            print(f"Vehículos anotados (categoría/confianza/calles): {len(self.completed_vehicle_records)}")
            if self.journey_csv_path and self.journey_csv_path.exists():
                print(f"📝 CSV de anotaciones: {self.journey_csv_path}")
            print(f"{'='*60}\n")
            
            # Exportar Excel/CSV automáticamente
            self.after(0, self.auto_export_results)
            
            self.after(0, self.processing_finished)
            
        except Exception as e:
            print(f"\n❌ ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            self.after(0, lambda: messagebox.showerror("Error", f"Error: {str(e)}"))
            self.after(0, self.processing_finished)
    
    def stop_processing(self):
        """Detiene procesamiento"""
        self.processing = False
        self.is_paused = False
    
    def toggle_pause(self):
        """Pausa/Reanuda"""
        # Alternar estado de pausa
        self.is_paused = not self.is_paused

        if not self.is_paused:
            # Ahora está reproduciendo -> suspender modo checkpoint si estaba activo
            if self.checkpoint_mode:
                self._suspend_checkpoint_mode()
            self.pause_btn.configure(text="⏸ Pausar")
        else:
            # Ahora está en pausa -> si antes del play el modo estaba activo, restaurarlo
            if self._checkpoint_was_active_before_play:
                self._restore_checkpoint_mode()
            self.pause_btn.configure(text="▶ Reanudar")
    
    def on_timeline_change(self, value):
        """Cambio en timeline (solo si no está procesando)"""
        if not self.processing and self.video_player:
            frame_num = int(value)
            ret, frame = self.video_player.get_frame(frame_num)
            if ret:
                self.display_frame(frame, [])
    
    def processing_finished(self):
        """Callback al terminar"""
        self.processing = False
        self.is_paused = False
        self.process_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.pause_btn.configure(state="disabled")
        
        if self.detector:
            stats = self.detector.get_statistics()
            
            # Contar cruces totales
            total_entries = sum(1 for cp in self.checkpoints 
                              for info in cp.crossings.values() 
                              if info['direction'] == 'entrada')
            total_exits = sum(1 for cp in self.checkpoints 
                            for info in cp.crossings.values() 
                            if info['direction'] == 'salida')
            
            messagebox.showinfo(
                "Procesamiento Completado",
                f"✓ Video procesado exitosamente\n\n"
                f"Vehículos detectados: {stats['total_vehicles']}\n"
                f"Entradas: {total_entries}\n"
                f"Salidas: {total_exits}\n"
                f"Duración promedio: {stats['avg_duration']:.1f} frames"
            )
    
    def draw_checkpoints(self, frame):
        """Dibuja checkpoints en el frame"""
        output = frame.copy()
        
        for i, cp in enumerate(self.checkpoints, 1):
            # Dibujar línea
            cv2.line(output, cp.p1, cp.p2, cp.color, 3)
            
            # Dibujar puntos
            cv2.circle(output, cp.p1, 6, cp.color, -1)
            cv2.circle(output, cp.p2, 6, cp.color, -1)
            
            # Etiqueta
            mid_x = (cp.p1[0] + cp.p2[0]) // 2
            mid_y = (cp.p1[1] + cp.p2[1]) // 2
            
            # Contar cruces
            entries = sum(1 for info in cp.crossings.values() if info['direction'] == 'entrada')
            exits = sum(1 for info in cp.crossings.values() if info['direction'] == 'salida')
            
            label = f"{cp.name}: ↓{entries} ↑{exits}"
            
            # Fondo
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output, (mid_x - 5, mid_y - h - 10), (mid_x + w + 5, mid_y + 5), (0, 0, 0), -1)
            
            # Texto
            cv2.putText(output, label, (mid_x, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cp.color, 2)
        
        return output
    
    def display_frame(self, frame, tracks):
        """Muestra frame con escalado dinámico que se ajusta al tamaño del canvas"""
        try:
            self.current_display_frame = frame.copy()
            
            # Dibujar checkpoints en el frame original
            display = self.draw_checkpoints(frame)
            
            # Dibujar intersecciones
            for intersection in self.intersections:
                display = intersection.draw(display, draw_vertices=self.intersection_mode)
            
            # Dibujar guía del editor de intersecciones
            if self.intersection_mode:
                display = self.intersection_editor.draw_guide(display)
            
            # Dibujar puntos temporales en modo checkpoint (en coordenadas originales)
            if self.checkpoint_mode:
                # Primer punto (verde brillante con borde blanco)
                if len(self.temp_checkpoint_points) >= 1:
                    cv2.circle(display, self.temp_checkpoint_points[0], 12, (0, 255, 0), -1)
                    cv2.circle(display, self.temp_checkpoint_points[0], 15, (255, 255, 255), 3)
                
                # Segundo punto si hay 2 puntos (sin línea, solo puntos)
                if len(self.temp_checkpoint_points) == 2:
                    cv2.circle(display, self.temp_checkpoint_points[1], 12, (0, 255, 0), -1)
                    cv2.circle(display, self.temp_checkpoint_points[1], 15, (255, 255, 255), 3)
            
            rgb_frame = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            
            h, w = rgb_frame.shape[:2]
            self.last_frame_size = (w, h)
            
            # Obtener tamaño actual del canvas
            canvas_w = self.video_canvas.winfo_width()
            canvas_h = self.video_canvas.winfo_height()
            
            # Si el canvas no está inicializado, usar valores por defecto
            if canvas_w <= 1 or canvas_h <= 1:
                canvas_w, canvas_h = 1200, 700
            
            # Calcular escala adaptativa basada en el canvas actual
            scale_x = canvas_w / w
            scale_y = canvas_h / h
            scale = min(scale_x, scale_y)  # Mantener aspect ratio
            
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            # Guardar parámetros de transformación EXACTOS
            self.canvas_scale = scale
            self.canvas_offset_x = (canvas_w - new_w) // 2
            self.canvas_offset_y = (canvas_h - new_h) // 2
            self.canvas_display_w = new_w
            self.canvas_display_h = new_h
            
            resized = cv2.resize(rgb_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            
            # Convertir a formato PIL
            image = Image.fromarray(resized)
            photo = ImageTk.PhotoImage(image)
            
            # Limpiar canvas y dibujar imagen en posición exacta
            self.video_canvas.delete("all")
            self.canvas_image_id = self.video_canvas.create_image(
                self.canvas_offset_x, 
                self.canvas_offset_y,
                anchor="nw",
                image=photo
            )
            self.canvas_image_ref = photo  # Mantener referencia
            
        except Exception as e:
            print(f"Error mostrando frame: {e}")
    
    def update_progress(self, progress, current, total):
        """Actualiza progreso - nuevo diseño"""
        self.progress_bar.set(progress)
        percentage = int(progress * 100)
        # Format as timecode if fps is known
        try:
            fps = self.video_player.fps if self.video_player else 25.0
            secs = int(current / fps)
            h, m, s = secs // 3600, (secs % 3600) // 60, secs % 60
            tc = f"{h:02d}:{m:02d}:{s:02d}"
        except Exception:
            tc = "00:00:00"
        self.progress_label.configure(text=f"{tc}  |  FRAME {current}/{total}")
        self._progress_pct_label.configure(text=f"{percentage}% COMPLETADO")
    
    def update_statistics(self, stats):
        """Actualiza estadísticas - nuevo diseño dashboard"""
        self.stat_cards["total_vehicles"].configure(text=str(stats.get('total_vehicles', 0)))
        self.stat_cards["current_tracks"].configure(text=str(stats.get('current_tracks', 0)))
        self.stat_cards["total_entries"].configure(text=str(stats.get('total_entries', 0)))
        self.stat_cards["total_exits"].configure(text=str(stats.get('total_exits', 0)))
        avg = stats.get('avg_duration', 0)
        self.stat_cards["avg_duration"].configure(text=f"{avg:.0f}s")
        fps = stats.get('processing_fps', 0)
        try:
            self._fps_label.configure(text=f"FPS: {fps:.1f}  |  BUF: OK")
        except Exception:
            pass
    
    def update_tracking_table(self, tracks, frame_idx):
        """Actualiza la tabla de seguimiento - SOLO vehículos activos en pantalla"""
        # Ocultar mensaje de espera si existe
        if hasattr(self, 'table_empty_label') and self.table_empty_label.winfo_exists():
            self.table_empty_label.grid_forget()
        
        # Obtener IDs activos en este frame
        active_ids = set()
        
        for track in tracks:
            tid = track.get('track_id')
            if tid is None:
                continue
            
            active_ids.add(tid)
            cls = track.get('class', 2)
            vehicle_type = VEHICLE_CLASSES.get(cls, 'unknown')
            
            # Obtener checkpoints cruzados
            checkpoints_str = ""
            if tid in self.vehicle_journeys:
                journeys = self.vehicle_journeys[tid]
                checkpoints_list = []
                for j in journeys:
                    place, movement = normalize_crossing_entry(j)
                    checkpoints_list.append(f"{place}({movement[0].upper()})" if movement else place)
                checkpoints_str = " → ".join(checkpoints_list) if checkpoints_list else "---"
            else:
                checkpoints_str = "---"
            
            # Estado - SOLO activos
            estado = "🟢 En Pantalla"
            
            # Si el ID ya existe, actualizar
            if tid in self.table_rows:
                row_widgets = self.table_rows[tid]
                row_widgets['tipo'].configure(text=vehicle_type.upper())
                row_widgets['checkpoints'].configure(text=checkpoints_str)
                row_widgets['estado'].configure(text=estado)
            else:
                # Crear nueva fila
                row_num = self.table_row_count
                self.table_row_count += 1
                
                # Alternar color de fondo para mejor legibilidad
                bg_color = ("#ffffff", "#2b2b2b") if row_num % 2 == 0 else ("#f5f5f5", "#333333")
                
                row_frame = ctk.CTkFrame(
                    self.table_scroll,
                    fg_color=bg_color,
                    corner_radius=4
                )
                row_frame.grid(row=row_num, column=0, columnspan=4, sticky="ew", pady=1, padx=2)
                row_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)
                
                # ID
                id_label = ctk.CTkLabel(
                    row_frame,
                    text=f"#{tid}",
                    font=ctk.CTkFont(size=11, weight="bold"),
                    text_color=("#3a7ebf", "#5a9edf")
                )
                id_label.grid(row=0, column=0, padx=5, pady=5, sticky="w")
                
                # Tipo
                tipo_label = ctk.CTkLabel(
                    row_frame,
                    text=vehicle_type.upper(),
                    font=ctk.CTkFont(size=10)
                )
                tipo_label.grid(row=0, column=1, padx=5, pady=5)
                
                # Checkpoints
                checkpoints_label = ctk.CTkLabel(
                    row_frame,
                    text=checkpoints_str,
                    font=ctk.CTkFont(size=10),
                    wraplength=300,
                    justify="left"
                )
                checkpoints_label.grid(row=0, column=2, padx=5, pady=5, sticky="w")
                
                # Estado
                estado_label = ctk.CTkLabel(
                    row_frame,
                    text=estado,
                    font=ctk.CTkFont(size=10),
                    text_color=("#00aa00", "#00ff00")
                )
                estado_label.grid(row=0, column=3, padx=5, pady=5)
                
                # Guardar referencias
                self.table_rows[tid] = {
                    'frame': row_frame,
                    'id': id_label,
                    'tipo': tipo_label,
                    'checkpoints': checkpoints_label,
                    'estado': estado_label
                }
        
        # ELIMINAR vehículos que ya no están en pantalla (optimización de memoria y rendimiento)
        for tid in list(self.table_rows.keys()):
            if tid not in active_ids:
                # Destruir widgets
                if tid in self.table_rows:
                    self.table_rows[tid]['frame'].destroy()
                    del self.table_rows[tid]
        
        # Reorganizar índices de filas (compactar)
        if len(self.table_rows) < self.table_row_count:
            self.table_row_count = len(self.table_rows)
    
    def _build_place_stats(self):
        """
        Calcula estadísticas por cada calle/checkpoint a partir del detalle de
        cruces acumulado (self.crossing_detail_rows): total de cruces,
        entradas/salidas, vehículos únicos y confianza promedio.
        """
        stats_by_place = {}
        for row in self.crossing_detail_rows:
            place = row['Calle_Checkpoint']
            entry = stats_by_place.setdefault(place, {
                'Calle_Checkpoint': place,
                'Total_Cruces': 0,
                'Entradas': 0,
                'Salidas': 0,
                'vehiculos_unicos': set(),
                'confianzas': []
            })
            entry['Total_Cruces'] += 1
            movimiento = (row.get('Tipo_Movimiento') or '').lower()
            if movimiento == 'entrada':
                entry['Entradas'] += 1
            elif movimiento == 'salida':
                entry['Salidas'] += 1
            entry['vehiculos_unicos'].add(row['ID_Vehiculo'])
            try:
                entry['confianzas'].append(float(row.get('Confianza', 0.0)))
            except (TypeError, ValueError):
                pass

        place_stats = []
        for entry in stats_by_place.values():
            confs = entry.pop('confianzas')
            vehiculos = entry.pop('vehiculos_unicos')
            entry['Vehiculos_Unicos'] = len(vehiculos)
            entry['Confianza_Promedio'] = f"{(sum(confs) / len(confs)):.3f}" if confs else "0.000"
            place_stats.append(entry)

        return sorted(place_stats, key=lambda e: e['Calle_Checkpoint'])

    def auto_export_results(self):
        """Exporta resultados automáticamente al finalizar procesamiento"""
        if not self.detector:
            return
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # Crear carpeta de exportación si no existe
        export_dir = ROOT_DIR / "exports"
        export_dir.mkdir(exist_ok=True)

        # Exportar Excel final con la anotación completa: Resumen_Vehiculos
        # (categoría, confianza, orden de llegada, calle origen/destino),
        # Detalle_Cruces (cada checkpoint/calle cruzado) y Estadisticas_Por_Calle
        if self.completed_vehicle_records:
            excel_path = export_dir / f"anotaciones_{timestamp}.xlsx"
            place_stats = self._build_place_stats()
            success = ExcelExporter.export_full_report(
                self.completed_vehicle_records,
                self.crossing_detail_rows,
                place_stats,
                str(excel_path)
            )
            if success:
                print(f"\n✅ Excel de anotación exportado: {excel_path}")
                print(f"   📊 Vehículos anotados: {len(self.completed_vehicle_records)}")
                print(f"   📍 Calles/checkpoints con estadísticas: {len(place_stats)}")
        else:
            print("\n⚠️  No hay vehículos anotados para exportar "
                  "(¿se definieron checkpoints o intersecciones antes de procesar?)")

        if self.journey_csv_path and self.journey_csv_path.exists():
            print(f"✅ CSV de anotaciones ya guardado en: {self.journey_csv_path}")
        print(f"✅ CSV en tiempo real ya guardado en: runs/detect/track_history.csv")
    
    def on_closing(self):
        """Cierre de ventana"""
        if self.processing:
            if messagebox.askokcancel("Salir", "¿Desea salir?"):
                self.processing = False
                if self.processing_thread:
                    self.processing_thread.join(timeout=2)
                if self.video_player:
                    self.video_player.release()
                self.destroy()
        else:
            if self.video_player:
                self.video_player.release()
            self.destroy()


def main():
    """Punto de entrada"""
    app = TrafficAnalyzerAdvanced()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()

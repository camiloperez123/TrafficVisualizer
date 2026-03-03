# Guía de Uso - Traffic Analyzer

## Inicio Rápido

### Ejecutar la Aplicación

```bash
# Activar entorno virtual
source .venv/bin/activate  # Linux/macOS
# o
.venv\Scripts\activate  # Windows

# Ejecutar aplicación
python -m src.app
```

## Interfaz Gráfica

### Panel Lateral (Controles)

1. **Cargar Video**
   - Click en "Cargar Video"
   - Selecciona archivo MP4, AVI, MOV o MKV
   - El video se cargará automáticamente

2. **Configuración de Detección**
   - **Modelo**: Selecciona YOLOv8n (rápido) o YOLOv8m (preciso)
   - **Tracker**: OC-SORT (recomendado), BoT-SORT o ByteTrack
   - **Umbral de Confianza**: Ajusta el slider (0.1-0.9)
     - Bajo (0.25): Más detecciones, más falsos positivos
     - Alto (0.5): Menos detecciones, más precisas

3. **Controles de Reproducción**
   - ▶️ Play/Pause
   - Timeline: Click para saltar a frame específico
   - Velocidad: Ajusta FPS de reproducción

### Panel Principal (Video)

1. **Visualización**
   - Bounding boxes coloreados por tipo de vehículo:
     - 🟢 Verde: Car
     - 🟠 Naranja: Motorcycle
     - 🔴 Rojo: Bus
     - 🔵 Azul: Truck

2. **Información en Pantalla**
   - ID del vehículo
   - Tipo de vehículo
   - Confianza de detección

## Crear Checkpoints

### Modo Drawing

1. Click en "Crear Checkpoint"
2. Ingresa nombre del checkpoint
3. Click en dos puntos del video para dibujar una línea
4. La línea aparecerá en rojo

### Análisis de Direcciones

- **Entrada**: Vehículo cruza de abajo hacia arriba
- **Salida**: Vehículo cruza de arriba hacia abajo

### Estadísticas en Tiempo Real

El panel muestra:
- Total de vehículos únicos
- Entradas por checkpoint
- Salidas por checkpoint
- Detecciones por tipo de vehículo

## Procesamiento Automático

### Procesar Video Completo

1. Click en "Procesar Video Completo"
2. Confirma en el diálogo
3. Espera mientras se procesa (barra de progreso)
4. Se generará archivo Excel automáticamente

### Exportar Resultados

**Formato Excel (.xlsx)**
- Hoja 1: Lista de vehículos detectados
- Hoja 2: Estadísticas por checkpoint
- Hoja 3: Resumen temporal

**Formato CSV (.csv)**
- Archivo simple con todos los registros

### Ubicación de Resultados

Los archivos se guardan en:
```
data/results/
├── track_history_YYYYMMDD_HHMMSS.xlsx
└── checkpoints_YYYYMMDD_HHMMSS.csv
```

## Casos de Uso

### Análisis de Tráfico Simple

1. Cargar video
2. Crear checkpoint horizontal en zona de interés
3. Procesar video completo
4. Revisar Excel con conteos

### Análisis de Intersección

1. Crear múltiples checkpoints
2. Nombrar por dirección (ej: "Norte", "Sur", "Este", "Oeste")
3. Procesar video
4. Analizar flujo por dirección en Excel

### Monitoreo en Tiempo Real

1. Cargar video o stream
2. Configurar tracker rápido (ByteTrack)
3. Usar modelo ligero (YOLOv8n)
4. Observar estadísticas en vivo

## Atajos de Teclado

- `Space`: Play/Pause
- `←/→`: Avanzar/retroceder frame
- `Ctrl+O`: Abrir video
- `Ctrl+E`: Exportar resultados
- `Ctrl+Q`: Salir

## Tips de Rendimiento

### Para Videos Largos
- Usa YOLOv8n en lugar de YOLOv8m
- Reduce umbral de confianza solo si es necesario
- Procesa en modo batch (sin visualización)

### Para Mayor Precisión
- Usa YOLOv8m
- Ajusta umbral de confianza a 0.4-0.5
- Usa OC-SORT o BoT-SORT

### Para Escenas Complejas
- Usa BoT-SORT (mejor re-identificación)
- Aumenta max_age en config.json
- Reduce IoU threshold para matching más permisivo

## Solución de Problemas Comunes

### "No detecta vehículos"
- Baja el umbral de confianza a 0.25
- Verifica que el video tenga buena iluminación
- Usa YOLOv8m para mejor detección

### "Muchos falsos positivos"
- Sube el umbral de confianza a 0.4
- Activa filtrado por movimiento en config.json
- Usa NMS más agresivo

### "Vehículos cambian de ID"
- Usa OC-SORT en lugar de ByteTrack
- Aumenta max_age a 60-90 frames
- Reduce min_hits a 1

### "Procesamiento muy lento"
- Cambia a YOLOv8n
- Procesa con GPU si está disponible
- Reduce resolución del video

## Configuración Avanzada

Edita `config/config.json` para:

```json
{
  "detection": {
    "confidence_threshold": 0.35,
    "motion_filter": true,
    "min_area": 600
  },
  "tracking": {
    "default_tracker": "ocsort",
    "max_age": 60,
    "display_hold": 6
  }
}
```

Ver documentación completa en `docs/API.md`

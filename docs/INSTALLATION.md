# Guía de Instalación

## Requisitos del Sistema

### Mínimos
- Python 3.8 o superior
- 8 GB RAM
- 2 GB espacio en disco
- Sistema operativo: Linux, macOS, o Windows 10+

### Recomendados
- Python 3.10+
- 16 GB RAM
- GPU NVIDIA con CUDA 11.8+ (para procesamiento acelerado)
- 5 GB espacio en disco

## Instalación Paso a Paso

### 1. Clonar el Repositorio

```bash
git clone https://github.com/Zoiio5/vicuvenv.git
cd vicuvenv
```

### 2. Crear Entorno Virtual

```bash
# Linux/macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
.venv\Scripts\activate
```

### 3. Instalar Dependencias

```bash
# Usando el script de instalación (recomendado)
bash scripts/install.sh

# O manualmente
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Descargar Modelos

Los modelos YOLO se descargarán automáticamente en el primer uso. Para descargarlos manualmente:

```bash
# YOLOv8n (rápido, ~6MB)
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# YOLOv8m (preciso, ~50MB)
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
```

Mueve los modelos a `data/models/`:
```bash
mv yolov8*.pt data/models/
```

### 5. Verificar Instalación

```bash
python -c "import cv2; import customtkinter; from ultralytics import YOLO; print('✓ Todo instalado correctamente')"
```

## Instalación con GPU (CUDA)

### Para NVIDIA GPU

1. Instalar CUDA Toolkit 11.8+: https://developer.nvidia.com/cuda-downloads

2. Instalar PyTorch con soporte CUDA:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

3. Verificar CUDA:

```bash
python -c "import torch; print(f'CUDA disponible: {torch.cuda.is_available()}')"
```

## Solución de Problemas

### Error: "No module named 'cv2'"
```bash
pip install opencv-python opencv-contrib-python
```

### Error: "No module named 'customtkinter'"
```bash
pip install customtkinter
```

### Error al cargar video
Instala codecs adicionales:
```bash
# Linux
sudo apt-get install ffmpeg libsm6 libxext6

# macOS
brew install ffmpeg
```

### Rendimiento lento en CPU
- Usa YOLOv8n en lugar de YOLOv8m
- Reduce la resolución del video
- Procesa menos frames por segundo

## Configuración Inicial

1. Edita `config/config.json`:
```json
{
  "detection": {
    "model_path": "data/models/yolov8n.pt",
    "confidence_threshold": 0.35
  }
}
```

2. Coloca tus videos en `data/videos/`

3. Ejecuta la aplicación:
```bash
python -m src.app
```

## Actualización

```bash
git pull origin main
pip install -r requirements.txt --upgrade
```

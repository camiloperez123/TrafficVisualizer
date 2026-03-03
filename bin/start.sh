#!/bin/bash
# Script de inicio rápido para Traffic Analyzer
# Ubicación: bin/start.sh

# Obtener directorio del proyecto (padre de bin/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Colores
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo ""
echo -e "${BLUE}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║                                                            ║${NC}"
echo -e "${BLUE}║              ${GREEN}Traffic Analyzer v1.0.0${BLUE}                   ║${NC}"
echo -e "${BLUE}║          Sistema de Análisis de Tráfico Vehicular         ║${NC}"
echo -e "${BLUE}║                                                            ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""

cd "$PROJECT_DIR"

# Verificar si el entorno virtual existe
if [ ! -d ".venv" ]; then
    echo -e "${YELLOW}⚠ Entorno virtual no encontrado${NC}"
    echo -e "${BLUE}→${NC} Creando entorno virtual..."
    python3 -m venv .venv
    echo -e "${GREEN}✓${NC} Entorno virtual creado"
fi

# Activar entorno virtual
echo -e "${BLUE}→${NC} Activando entorno virtual..."
source "$PROJECT_DIR/.venv/bin/activate"

# Verificar si las dependencias están instaladas
if ! python3 -c "import customtkinter" 2>/dev/null; then
    echo -e "${YELLOW}⚠ Dependencias no instaladas${NC}"
    echo -e "${BLUE}→${NC} Instalando dependencias (esto puede tardar varios minutos)..."
    pip install --upgrade pip -q
    pip install -r requirements.txt -q
    echo -e "${GREEN}✓${NC} Dependencias instaladas"
fi

# Verificar modelos
if [ ! -f "data/models/yolov8n.pt" ] && [ ! -f "data/models/yolov8m.pt" ]; then
    echo ""
    echo -e "${YELLOW}⚠ No se encontraron modelos YOLO${NC}"
    echo -e "${BLUE}→${NC} Descarga los modelos desde:"
    echo "   https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
    echo "   https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8m.pt"
    echo ""
    echo -e "${BLUE}→${NC} Colócalos en: data/models/"
    echo ""
    read -p "¿Deseas que el script descargue yolov8n.pt automáticamente? (s/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[SsYy]$ ]]; then
        echo -e "${BLUE}→${NC} Descargando yolov8n.pt..."
        wget -q --show-progress -O data/models/yolov8n.pt https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
        echo -e "${GREEN}✓${NC} Modelo descargado"
    fi
fi

# Ejecutar aplicación
echo ""
echo -e "${GREEN}✓${NC} Todo listo!"
echo -e "${BLUE}→${NC} Iniciando Traffic Analyzer..."
echo ""
python3 -m src.app

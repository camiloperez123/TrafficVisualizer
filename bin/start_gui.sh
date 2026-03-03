#!/bin/bash

# ============================================================================
# SCRIPT DE INICIO DE LA GUI CON DETECCIÓN AUTOMÁTICA DE SERVIDOR
# ============================================================================
# Uso:
#   ./start_gui.sh                    # Inicia GUI con configuración guardada
#   ./start_gui.sh --local            # Forzar modo local
#   ./start_gui.sh --remote [URL]     # Usar servidor remoto específico
# ============================================================================

set -e

# Obtener directorio del proyecto
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Colores
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

CONFIG_FILE="$PROJECT_DIR/.server_config"

print_header() {
    echo -e "${BLUE}"
    echo "╔════════════════════════════════════════════════════════════════╗"
    echo "║           🎨 VIDEO PROCESSING GUI - LAUNCHER 🎨               ║"
    echo "╚════════════════════════════════════════════════════════════════╝"
    echo -e "${NC}"
}

print_success() { echo -e "${GREEN}✅ $1${NC}"; }
print_error() { echo -e "${RED}❌ $1${NC}"; }
print_warning() { echo -e "${YELLOW}⚠️  $1${NC}"; }
print_info() { echo -e "${BLUE}ℹ️  $1${NC}"; }

# Verificar dependencias
check_dependencies() {
    if [ ! -d ".venv" ]; then
        print_error "Entorno virtual no encontrado"
        print_info "Ejecuta primero: python3 -m venv .venv"
        exit 1
    fi
    
    source .venv/bin/activate
    
    # Verificar paquetes necesarios
    python3 -c "import customtkinter, pandas, openpyxl" 2>/dev/null || {
        print_warning "Instalando dependencias de GUI..."
        pip install -q customtkinter pandas openpyxl requests sseclient-py
    }
}

# Leer configuración del servidor
read_server_config() {
    if [ -f "$CONFIG_FILE" ]; then
        mode=$(head -n 1 "$CONFIG_FILE")
        url=$(tail -n 1 "$CONFIG_FILE")
        echo "$mode|$url"
    else
        echo "NONE|"
    fi
}

# Iniciar GUI
start_gui() {
    local mode="$1"
    local url="$2"
    
    print_header
    
    check_dependencies
    
    source .venv/bin/activate
    
    # Configurar variables de entorno
    if [ "$mode" = "LOCAL" ]; then
        export VIDEO_PROCESSING_MODE="local"
        export VIDEO_PROCESSING_SERVER=""
        print_info "Modo: PROCESAMIENTO LOCAL"
        
    elif [ "$mode" = "REMOTE" ]; then
        export VIDEO_PROCESSING_MODE="remote"
        export VIDEO_PROCESSING_SERVER="$url"
        print_info "Modo: SERVIDOR REMOTO"
        print_info "URL: $url"
        
        # Verificar servidor
        if command -v curl &> /dev/null; then
            response=$(curl -s -o /dev/null -w "%{http_code}" "$url/api/health" 2>/dev/null || echo "000")
            if [ "$response" = "200" ]; then
                print_success "Servidor remoto disponible"
            else
                print_warning "Servidor remoto no responde"
                print_warning "La GUI iniciará pero necesitarás configurar el servidor manualmente"
            fi
        fi
        
    else
        export VIDEO_PROCESSING_MODE="local"
        export VIDEO_PROCESSING_SERVER=""
        print_warning "No hay configuración de servidor"
        print_info "Iniciando en modo LOCAL por defecto"
        echo ""
        print_info "Para configurar servidor remoto, ejecuta:"
        echo "  ./start_server.sh --colab   (Google Colab)"
        echo "  ./start_server.sh --cloud [URL]   (Servidor existente)"
        echo ""
    fi
    
    # Verificar archivo de aplicación
    if [ -f "src/app.py" ]; then
        APP_FILE="src/app.py"
    elif [ -f "gui_video_processor.py" ]; then
        APP_FILE="gui_video_processor.py"
    elif [ -f "app.py" ]; then
        APP_FILE="app.py"
    else
        print_error "No se encuentra archivo de aplicación (app.py, src/app.py, gui_video_processor.py)"
        exit 1
    fi
    
    print_success "Iniciando GUI..."
    echo ""
    
    python3 "$APP_FILE"
}

# Main
case "${1:-}" in
    --local)
        start_gui "LOCAL" ""
        ;;
    --remote)
        if [ -z "${2:-}" ]; then
            print_error "Debes proporcionar la URL del servidor"
            exit 1
        fi
        
        # Guardar configuración
        echo "REMOTE" > "$CONFIG_FILE"
        echo "$2" >> "$CONFIG_FILE"
        
        start_gui "REMOTE" "$2"
        ;;
    "")
        # Leer configuración guardada
        config=$(read_server_config)
        mode=$(echo "$config" | cut -d'|' -f1)
        url=$(echo "$config" | cut -d'|' -f2)
        
        start_gui "$mode" "$url"
        ;;
    *)
        echo "Uso: ./start_gui.sh [--local|--remote URL]"
        exit 1
        ;;
esac

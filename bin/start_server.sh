#!/bin/bash

# ============================================================================
# SCRIPT DE INICIO DEL SERVIDOR DE PROCESAMIENTO DE VIDEO
# ============================================================================
# Uso:
#   ./start_server.sh                    # Iniciar servidor local
#   ./start_server.sh --local            # Iniciar servidor local explícitamente
#   ./start_server.sh --colab            # Configurar servidor en Google Colab
#   ./start_server.sh --cloud [URL]      # Conectar a servidor remoto existente
# ============================================================================

set -e  # Salir si hay error

# Obtener directorio del proyecto
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Directorio del proyecto
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Archivo de configuración para servidor remoto
CONFIG_FILE="$PROJECT_DIR/.server_config"

# ============================================================================
# FUNCIONES
# ============================================================================

print_header() {
    echo -e "${BLUE}"
    echo "╔════════════════════════════════════════════════════════════════╗"
    echo "║        🚀 VIDEO PROCESSING SERVER - LAUNCHER 🚀               ║"
    echo "╚════════════════════════════════════════════════════════════════╝"
    echo -e "${NC}"
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

# Verificar dependencias
check_dependencies() {
    print_info "Verificando dependencias..."
    
    # Python 3
    if ! command -v python3 &> /dev/null; then
        print_error "Python 3 no está instalado"
        exit 1
    fi
    
    # Verificar virtualenv
    if [ ! -d ".venv" ]; then
        print_warning "Entorno virtual no encontrado. Creando..."
        python3 -m venv .venv
    fi
    
    print_success "Dependencias verificadas"
}

# Instalar dependencias del servidor
install_server_deps() {
    print_info "Instalando dependencias del servidor..."
    
    source .venv/bin/activate
    
    pip install -q flask flask-cors ultralytics opencv-python requests sseclient-py 2>/dev/null || {
        print_error "Error instalando dependencias"
        exit 1
    }
    
    print_success "Dependencias instaladas"
}

# Verificar si hay GPU disponible
check_gpu() {
    python3 -c "
import torch
if torch.cuda.is_available():
    print('GPU disponible: ' + torch.cuda.get_device_name(0))
    exit(0)
else:
    print('No hay GPU disponible')
    exit(1)
" 2>/dev/null
    return $?
}

# Iniciar servidor local
start_local_server() {
    print_header
    print_info "Iniciando servidor LOCAL..."
    
    check_dependencies
    install_server_deps
    
    # Verificar GPU
    if check_gpu; then
        print_success "GPU detectada - rendimiento óptimo"
    else
        print_warning "No hay GPU - el procesamiento será más lento"
        read -p "¿Deseas continuar de todas formas? (y/n): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            print_info "Operación cancelada"
            exit 0
        fi
    fi
    
    # Obtener IP local
    LOCAL_IP=$(hostname -I | awk '{print $1}')
    
    echo ""
    print_success "Servidor iniciando en:"
    echo -e "  ${GREEN}Local:${NC}  http://localhost:5000"
    echo -e "  ${GREEN}Red:${NC}    http://${LOCAL_IP}:5000"
    echo ""
    print_info "Presiona Ctrl+C para detener el servidor"
    echo ""
    
    # Guardar configuración
    echo "LOCAL" > "$CONFIG_FILE"
    echo "http://localhost:5000" >> "$CONFIG_FILE"
    
    # Iniciar servidor
    source .venv/bin/activate
    cd "$PROJECT_DIR"
    python3 server/video_processing_server.py
}

# Configurar servidor en Google Colab
setup_colab_server() {
    print_header
    print_info "Configurando servidor en GOOGLE COLAB..."
    
    # Crear notebook de Colab
    COLAB_NOTEBOOK="$PROJECT_DIR/server/Video_Processing_Server_Colab.ipynb"
    
    cat > "$COLAB_NOTEBOOK" << 'NOTEBOOK_EOF'
{
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# 🚀 Video Processing Server - Google Colab\n",
        "\n",
        "Este notebook inicia un servidor de procesamiento de video con GPU.\n",
        "\n",
        "**Pasos:**\n",
        "1. Runtime → Change runtime type → GPU (T4)\n",
        "2. Ejecutar todas las celdas\n",
        "3. Copiar la URL pública de ngrok\n",
        "4. Usar esa URL en tu aplicación local"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "# Instalar dependencias\n",
        "!pip install -q flask flask-cors ultralytics opencv-python-headless pyngrok"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "# Verificar GPU\n",
        "import torch\n",
        "print(f\"GPU disponible: {torch.cuda.is_available()}\")\n",
        "if torch.cuda.is_available():\n",
        "    print(f\"GPU: {torch.cuda.get_device_name(0)}\")"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "# Crear servidor\n",
        "%%writefile video_processing_server.py\n"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "# Configurar ngrok (requiere token gratuito de https://ngrok.com)\n",
        "from pyngrok import ngrok, conf\n",
        "\n",
        "# OPCIONAL: Agregar tu token de ngrok para sesiones persistentes\n",
        "# ngrok.set_auth_token(\"TU_TOKEN_AQUI\")\n",
        "\n",
        "print(\"⚠️  Si no tienes token de ngrok:\")\n",
        "print(\"   1. Crear cuenta gratis en https://dashboard.ngrok.com/signup\")\n",
        "print(\"   2. Copiar token de https://dashboard.ngrok.com/get-started/your-authtoken\")\n",
        "print(\"   3. Descomentar línea ngrok.set_auth_token() arriba\")"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "# Iniciar servidor en background\n",
        "import threading\n",
        "from flask import Flask\n",
        "\n",
        "# Importar y ejecutar servidor\n",
        "import video_processing_server\n",
        "app = video_processing_server.app\n",
        "\n",
        "thread = threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000, debug=False))\n",
        "thread.daemon = True\n",
        "thread.start()\n",
        "\n",
        "print(\"✅ Servidor iniciado en puerto 5000\")"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "# Exponer con ngrok\n",
        "public_url = ngrok.connect(5000)\n",
        "\n",
        "print(\"\\n\" + \"=\"*70)\n",
        "print(\"🌐 SERVIDOR PÚBLICO DISPONIBLE:\")\n",
        "print(\"=\"*70)\n",
        "print(f\"\\n   {public_url}\\n\")\n",
        "print(\"=\"*70)\n",
        "print(\"\\n📋 COPIA ESTA URL y úsala en tu aplicación local\")\n",
        "print(\"\\n⚠️  IMPORTANTE: Mantén este notebook ejecutándose\")\n",
        "print(\"   Si cierras el notebook, el servidor se detendrá\\n\")"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "# Mantener servidor activo\n",
        "import time\n",
        "\n",
        "print(\"🟢 Servidor activo. Presiona el botón STOP para detener.\\n\")\n",
        "\n",
        "try:\n",
        "    while True:\n",
        "        time.sleep(60)\n",
        "        print(\".\", end=\"\", flush=True)\n",
        "except KeyboardInterrupt:\n",
        "    print(\"\\n\\n🛑 Servidor detenido\")\n",
        "    ngrok.disconnect(public_url)"
      ]
    }
  ],
  "metadata": {
    "accelerator": "GPU",
    "colab": {
      "gpuType": "T4",
      "provenance": []
    },
    "kernelspec": {
      "display_name": "Python 3",
      "name": "python3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 0
}
NOTEBOOK_EOF

    print_success "Notebook de Colab creado: $COLAB_NOTEBOOK"
    
    echo ""
    print_info "PASOS PARA USAR GOOGLE COLAB:"
    echo ""
    echo "  1️⃣  Abre el archivo creado en Google Colab:"
    echo "      ${YELLOW}$COLAB_NOTEBOOK${NC}"
    echo ""
    echo "  2️⃣  En Colab: Runtime → Change runtime type → GPU (T4)"
    echo ""
    echo "  3️⃣  Ejecuta todas las celdas (Runtime → Run all)"
    echo ""
    echo "  4️⃣  Copia la URL pública que aparece (ej: https://abc123.ngrok.io)"
    echo ""
    echo "  5️⃣  Ejecuta este script de nuevo con:"
    echo "      ${GREEN}./start_server.sh --cloud [URL_COPIADA]${NC}"
    echo ""
    
    # Copiar código del servidor al notebook
    if [ -f "$PROJECT_DIR/server/video_processing_server.py" ]; then
        print_info "Preparando código del servidor para Colab..."
        
        # Crear versión standalone del servidor
        python3 << 'PYEOF'
import json

# Leer servidor
with open('server/video_processing_server.py', 'r') as f:
    server_code = f.read()

# Leer notebook
with open('server/Video_Processing_Server_Colab.ipynb', 'r') as f:
    notebook = json.load(f)

# Insertar código en celda 3 (después de %%writefile)
notebook['cells'][3]['source'][0] = '%%writefile video_processing_server.py\n' + server_code

# Guardar
with open('server/Video_Processing_Server_Colab.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Código del servidor insertado en el notebook")
PYEOF
        
        print_success "Notebook listo para usar en Colab"
    fi
    
    echo ""
    print_warning "También puedes subir el notebook directamente a:"
    echo "  ${BLUE}https://colab.research.google.com/${NC}"
}

# Conectar a servidor remoto
connect_remote_server() {
    local server_url="$1"
    
    print_header
    print_info "Conectando a servidor remoto: $server_url"
    
    # Verificar conectividad
    print_info "Verificando servidor..."
    
    if command -v curl &> /dev/null; then
        response=$(curl -s -o /dev/null -w "%{http_code}" "$server_url/api/health" 2>/dev/null || echo "000")
        
        if [ "$response" = "200" ]; then
            print_success "Servidor remoto disponible"
            
            # Obtener info del servidor
            server_info=$(curl -s "$server_url/api/health" 2>/dev/null || echo "{}")
            echo ""
            echo -e "${GREEN}Información del servidor:${NC}"
            echo "$server_info" | python3 -m json.tool 2>/dev/null || echo "$server_info"
            echo ""
            
            # Guardar configuración
            echo "REMOTE" > "$CONFIG_FILE"
            echo "$server_url" >> "$CONFIG_FILE"
            
            print_success "Configuración guardada en $CONFIG_FILE"
            print_info "Ahora puedes ejecutar tu aplicación GUI"
            
        else
            print_error "Servidor no responde (HTTP $response)"
            print_info "Verifica que:"
            echo "  - El servidor esté ejecutándose"
            echo "  - La URL sea correcta"
            echo "  - No haya firewall bloqueando"
            exit 1
        fi
    else
        print_warning "curl no disponible, no se puede verificar servidor"
        print_info "Guardando configuración de todas formas..."
        
        echo "REMOTE" > "$CONFIG_FILE"
        echo "$server_url" >> "$CONFIG_FILE"
    fi
}

# Mostrar ayuda
show_help() {
    print_header
    echo "USO:"
    echo "  ./start_server.sh [OPCIÓN] [URL]"
    echo ""
    echo "OPCIONES:"
    echo "  (sin opción)           Iniciar servidor local"
    echo "  --local                Iniciar servidor local explícitamente"
    echo "  --colab                Configurar servidor en Google Colab"
    echo "  --cloud [URL]          Conectar a servidor remoto existente"
    echo "  --status               Ver estado del servidor configurado"
    echo "  --help                 Mostrar esta ayuda"
    echo ""
    echo "EJEMPLOS:"
    echo "  ./start_server.sh                                    # Servidor local"
    echo "  ./start_server.sh --colab                            # Setup Colab"
    echo "  ./start_server.sh --cloud https://abc.ngrok.io       # Remoto"
    echo "  ./start_server.sh --cloud http://192.168.1.10:5000   # Red local"
    echo ""
}

# Ver status
show_status() {
    print_header
    
    if [ ! -f "$CONFIG_FILE" ]; then
        print_warning "No hay configuración guardada"
        echo ""
        echo "Ejecuta primero:"
        echo "  ./start_server.sh --local   (para servidor local)"
        echo "  ./start_server.sh --colab   (para Google Colab)"
        exit 0
    fi
    
    mode=$(head -n 1 "$CONFIG_FILE")
    url=$(tail -n 1 "$CONFIG_FILE")
    
    print_info "Configuración actual:"
    echo ""
    echo "  Modo: $mode"
    echo "  URL:  $url"
    echo ""
    
    if command -v curl &> /dev/null; then
        print_info "Verificando servidor..."
        response=$(curl -s -o /dev/null -w "%{http_code}" "$url/api/health" 2>/dev/null || echo "000")
        
        if [ "$response" = "200" ]; then
            print_success "Servidor ACTIVO"
        else
            print_error "Servidor NO RESPONDE"
        fi
    fi
}

# ============================================================================
# MAIN
# ============================================================================

case "${1:-}" in
    --local)
        start_local_server
        ;;
    --colab)
        setup_colab_server
        ;;
    --cloud)
        if [ -z "${2:-}" ]; then
            print_error "Debes proporcionar la URL del servidor"
            echo "Ejemplo: ./start_server.sh --cloud https://abc123.ngrok.io"
            exit 1
        fi
        connect_remote_server "$2"
        ;;
    --status)
        show_status
        ;;
    --help|-h)
        show_help
        ;;
    "")
        # Por defecto: servidor local
        start_local_server
        ;;
    *)
        print_error "Opción desconocida: $1"
        show_help
        exit 1
        ;;
esac

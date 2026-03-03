#!/bin/bash
# Ejecutar Traffic Analyzer

echo "🚗 Traffic Analyzer - Iniciando..."

# Verificar entorno virtual
if [ ! -d ".venv" ]; then
    echo "⚠ Entorno virtual no encontrado. Ejecute ./install.sh primero"
    exit 1
fi

# Activar entorno virtual
source .venv/bin/activate

# Verificar si se pasa argumento para versión
if [ "$1" == "advanced" ] || [ "$1" == "pro" ]; then
    echo "Ejecutando versión AVANZADA con checkpoints..."
    python3 src/main_advanced.py
else
    echo "Ejecutando versión estándar..."
    python3 src/main_ctk.py
fi

# Desactivar al salir
deactivate

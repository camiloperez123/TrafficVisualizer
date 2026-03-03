#!/bin/bash
# Script de instalación para Traffic Analyzer

echo "==================================="
echo "Traffic Analyzer - Instalación"
echo "==================================="

# Verificar Python
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 no está instalado"
    exit 1
fi

echo "✓ Python encontrado: $(python3 --version)"

# Crear entorno virtual
echo ""
echo "Creando entorno virtual..."
python3 -m venv .venv

# Activar entorno virtual
echo "Activando entorno virtual..."
source .venv/bin/activate

# Actualizar pip
echo ""
echo "Actualizando pip..."
pip install --upgrade pip

# Instalar dependencias
echo ""
echo "Instalando dependencias..."
pip install -r requirements.txt

echo ""
echo "==================================="
echo "✓ Instalación completada"
echo "==================================="
echo ""
echo "Para ejecutar la aplicación:"
echo "  1. source .venv/bin/activate"
echo "  2. python src/main.py"
echo ""

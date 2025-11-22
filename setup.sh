#!/bin/bash

# Setup script for scam-detect project
# This script will:
# 1. Clone llama.cpp repository
# 2. Set up conda environment from environment.yml

set -e  # Exit on error

echo "================================================"
echo "  Scam Detect Project Setup Script"
echo "================================================"
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check if conda is installed
echo "[1/3] Checking for conda installation..."
if ! command -v conda &> /dev/null; then
    echo "ERROR: conda is not installed or not in PATH."
    echo "Please install Anaconda or Miniconda first:"
    echo "  https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi
echo "✓ conda found: $(conda --version)"
echo ""

# Clone llama.cpp if it doesn't exist
echo "[2/3] Setting up llama.cpp..."
if [ -d "llama.cpp" ]; then
    echo "✓ llama.cpp directory already exists, skipping clone"
else
    echo "Cloning llama.cpp repository..."
    git clone https://github.com/ggml-org/llama.cpp.git
    echo "✓ llama.cpp cloned successfully"
fi
echo ""

# Set up conda environment
echo "[3/3] Setting up conda environment..."
if conda env list | grep -q "^scam "; then
    echo "Conda environment 'scam' already exists."
    read -p "Do you want to recreate it? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing environment..."
        conda env remove -n scam -y
        echo "Creating new environment from environment.yml..."
        conda env create -f environment.yml
        echo "✓ Environment recreated successfully"
    else
        echo "Keeping existing environment"
    fi
else
    echo "Creating conda environment from environment.yml..."
    conda env create -f environment.yml
    echo "✓ Environment created successfully"
fi
echo ""

echo "================================================"
echo "  Setup Complete!"
echo "================================================"
echo ""
echo "To activate the environment, run:"
echo "  conda activate scam"
echo ""
echo "Next steps:"
echo "  1. Activate the environment: conda activate scam"
echo "  2. If needed, build llama.cpp by following instructions in llama.cpp/README.md"
echo "  3. Run your scam detection scripts"
echo ""


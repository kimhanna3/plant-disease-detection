#!/bin/bash

# Plant Disease Detection - Setup Script
# This script sets up the environment for the plant disease detection project

echo "=========================================="
echo "Plant Disease Detection - Setup"
echo "=========================================="
echo ""

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    echo "Please install Python 3.8 or higher"
    exit 1
fi

echo "✓ Python 3 found: $(python3 --version)"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

if [ $? -eq 0 ]; then
    echo "✓ Virtual environment created"
else
    echo "✗ Failed to create virtual environment"
    exit 1
fi

echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

if [ $? -eq 0 ]; then
    echo "✓ Virtual environment activated"
else
    echo "✗ Failed to activate virtual environment"
    exit 1
fi

echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1

if [ $? -eq 0 ]; then
    echo "✓ Pip upgraded"
else
    echo "⚠ Warning: Failed to upgrade pip"
fi

echo ""

# Install requirements
echo "Installing dependencies..."
echo "This may take several minutes..."
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✓ Dependencies installed successfully"
else
    echo "✗ Failed to install dependencies"
    echo "Please check requirements.txt and try again"
    exit 1
fi

echo ""

# Create output directory
echo "Creating output directory..."
mkdir -p output

echo ""
echo "=========================================="
echo "Setup completed successfully!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Train the model:"
echo "   python plant-disease-detection.py"
echo ""
echo "3. Run the API server:"
echo "   python app.py"
echo "   or"
echo "   uvicorn app:app --reload"
echo ""
echo "4. Test the API:"
echo "   python test_api.py"
echo ""
echo "For more information, see README.md"
echo "=========================================="

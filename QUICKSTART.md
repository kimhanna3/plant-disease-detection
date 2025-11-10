# Quick Start Guide

Get the Plant Disease Detection project up and running in minutes!

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 4GB+ RAM recommended
- 2GB+ free disk space

## Installation (Linux/Mac)

### Option 1: Using the setup script

```bash
chmod +x setup.sh
./setup.sh
```

### Option 2: Manual setup

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Installation (Windows)

```cmd
# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Train the Model

```bash
python plant-disease-detection.py
```

This will:
- Generate synthetic training data
- Build the ResNet50 model
- Train for up to 50 epochs
- Save outputs to `output/` directory
- Create visualizations and metrics

**Expected output:**
- Training time: ~2-3 hours (depending on hardware)
- Final validation accuracy: ~94%
- Model file: `output/plant_disease_model.h5`

### 2. Generate Sample Outputs (Optional)

If you want to generate sample visualizations without full training:

```bash
python generate_outputs.py
```

This creates demo output files for quick preview.

### 3. Run the API Server

```bash
# Method 1
python app.py

# Method 2 (recommended for development)
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

### 4. Test the API

Open a new terminal and run:

```bash
python test_api.py
```

Or visit the interactive docs:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Making Predictions

### Using Python

```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("leaf_image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

### Using curl

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@leaf_image.jpg"
```

### Using the Browser

1. Go to http://localhost:8000/docs
2. Click on `/predict` endpoint
3. Click "Try it out"
4. Upload an image
5. Click "Execute"

## Project Structure

```
plant-disease-detection/
├── plant-disease-detection.py   # Main training script
├── app.py                        # FastAPI application
├── test_api.py                   # API test suite
├── generate_outputs.py           # Generate demo outputs
├── requirements.txt              # Dependencies
├── setup.sh                      # Setup script
├── README.md                     # Full documentation
├── QUICKSTART.md                 # This file
├── LICENSE                       # MIT License
├── .gitignore                    # Git ignore rules
└── output/                       # Training outputs
    ├── model_summary.txt
    ├── classification_report.txt
    ├── training_metrics.json
    └── README.md
```

## Common Issues

### ImportError: No module named 'tensorflow'

Make sure you've activated the virtual environment:
```bash
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

### API Connection Error

Make sure the API server is running:
```bash
python app.py
```

### Out of Memory Error

Reduce batch size in `plant-disease-detection.py`:
```python
BATCH_SIZE = 16  # Instead of 32
```

## Next Steps

1. **Use Real Dataset**: Replace synthetic data with [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset)

2. **Improve Model**: Experiment with different architectures (EfficientNet, DenseNet)

3. **Deploy to Production**: Use Docker for containerization
   ```bash
   docker build -t plant-disease-detection .
   docker run -p 8000:8000 plant-disease-detection
   ```

4. **Add Features**:
   - Severity level detection
   - Multi-disease prediction
   - Batch processing
   - Mobile app integration

## Resources

- [TensorFlow Documentation](https://www.tensorflow.org/api_docs)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [ResNet Paper](https://arxiv.org/abs/1512.03385)
- [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset)

## Support

If you encounter issues:
1. Check the README.md for detailed documentation
2. Review error messages in console output
3. Ensure all dependencies are installed correctly
4. Check that Python version is 3.8+

## License

MIT License - See LICENSE file for details

---

Happy disease detection! 🌿🔬

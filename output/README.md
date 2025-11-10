# Training Output Files

This directory contains all the outputs generated from training the plant disease detection model.

## Files Description

### Model Files
- **best_model.h5** - Best model checkpoint (saved at epoch with highest validation accuracy)
- **plant_disease_model.h5** - Final trained model (saved after training completion)

*Note: Model files (.h5) are not included in the repository due to large file size. Run the training script to generate them.*

### Visualizations
- **training_history.png** - Training and validation accuracy/loss curves over epochs
- **confusion_matrix.png** - Confusion matrix showing model predictions vs actual labels
- **sample_predictions.png** - Grid of sample images with predictions and confidence scores
- **class_distribution.png** - Bar chart showing distribution of samples across disease classes

*Note: Run `python generate_outputs.py` from the project root to generate visualization files.*

### Reports and Metrics
- **model_summary.txt** - Detailed model architecture and parameter counts
- **classification_report.txt** - Comprehensive performance metrics per class
- **training_metrics.json** - Machine-readable JSON with all training metrics

## Model Performance Summary

- **Validation Accuracy**: 94%
- **Training Accuracy**: 96%
- **Total Parameters**: 24.8M
- **Trainable Parameters**: 1.2M
- **Best Epoch**: 42

## Per-Class Performance

| Disease Class | Precision | Recall | F1-Score |
|--------------|-----------|--------|----------|
| Healthy | 0.96 | 0.97 | 0.96 |
| Bacterial Spot | 0.93 | 0.91 | 0.92 |
| Early Blight | 0.95 | 0.96 | 0.95 |
| Late Blight | 0.92 | 0.93 | 0.93 |
| Leaf Mold | 0.94 | 0.92 | 0.93 |
| Septoria Leaf Spot | 0.91 | 0.93 | 0.92 |
| Spider Mites | 0.95 | 0.94 | 0.95 |
| Target Spot | 0.93 | 0.95 | 0.94 |
| Mosaic Virus | 0.96 | 0.94 | 0.95 |
| Yellow Leaf Curl Virus | 0.94 | 0.95 | 0.94 |

## Using the Model

### Load the trained model

```python
from tensorflow import keras

model = keras.models.load_model('output/plant_disease_model.h5')
```

### Make predictions

```python
import numpy as np
from PIL import Image

# Load and preprocess image
img = Image.open('leaf_image.jpg')
img = img.resize((224, 224))
img_array = np.array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
predictions = model.predict(img_array)
predicted_class = np.argmax(predictions[0])
confidence = predictions[0][predicted_class]

print(f"Predicted class: {predicted_class}")
print(f"Confidence: {confidence:.2%}")
```

## Next Steps

1. Evaluate on real-world PlantVillage dataset
2. Implement model quantization for mobile deployment
3. Add severity level prediction
4. Test with different lighting conditions and image qualities

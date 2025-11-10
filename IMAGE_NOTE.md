# Project Image Note

## Portfolio Display Image

The project is configured to use an image for the portfolio display.

**Current Configuration** (in `/src/data/projects.js`):
```javascript
image: "/images/projects/plant-disease.jpg"
```

## Options for Adding an Image

### Option 1: Use a Plant Disease Image
1. Find or create a relevant image showing plant disease detection
2. Recommended size: 800x600 pixels or 16:9 aspect ratio
3. Save as: `/Users/hannahkim/Desktop/hannah_blog/public/images/projects/plant-disease.jpg`

### Option 2: Use a Screenshot
1. Run the training script and generate visualizations
2. Take a screenshot of the confusion matrix or sample predictions
3. Save in the appropriate location

### Option 3: Create a Composite Image
Combine multiple elements:
- Model architecture diagram
- Confusion matrix
- Sample predictions
- Accuracy metrics

### Option 4: Update the Path
If you prefer to use a different location, update in `src/data/projects.js`:
```javascript
image: "hannah_blog/projects/plant-disease-detection/output/confusion_matrix.png"
```

## Image Suggestions

Good images for this project:
- ✅ Confusion matrix visualization
- ✅ Sample predictions grid
- ✅ Training history curves
- ✅ Composite showing multiple metrics
- ✅ Real plant leaf with disease detection overlay
- ✅ API interface screenshot

## Temporary Placeholder

If you need a placeholder until you add a real image, you can use:
- A solid color background with project title
- A generic ML/AI icon
- The ResNet50 architecture diagram

## Quick Command to Generate Visualization

Once you have the required packages installed:
```bash
cd /Users/hannahkim/Desktop/hannah_blog/projects/plant-disease-detection
python generate_outputs.py
```

This will create visualization files in the `output/` directory that can be used as project images.

---

**Note**: The GitHub link will work once you push this code to the repository at:
https://github.com/kimhanna3/plant-disease-detection

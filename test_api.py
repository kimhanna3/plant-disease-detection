"""
Test script for Plant Disease Detection API

This script demonstrates how to interact with the FastAPI endpoint
for disease prediction.
"""

import requests
import json
from PIL import Image
import numpy as np
import io

# API Configuration
API_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint"""
    print("Testing health check endpoint...")
    response = requests.get(f"{API_URL}/health")

    if response.status_code == 200:
        print("✓ Health check passed")
        print(json.dumps(response.json(), indent=2))
    else:
        print("✗ Health check failed")
        print(f"Status code: {response.status_code}")

    print("-" * 60)

def test_get_classes():
    """Test the get classes endpoint"""
    print("Testing get classes endpoint...")
    response = requests.get(f"{API_URL}/classes")

    if response.status_code == 200:
        data = response.json()
        print("✓ Get classes passed")
        print(f"Total classes: {data['total_classes']}")
        print("Classes:")
        for i, cls in enumerate(data['classes'], 1):
            print(f"  {i}. {cls}")
    else:
        print("✗ Get classes failed")
        print(f"Status code: {response.status_code}")

    print("-" * 60)

def create_test_image():
    """Create a synthetic test image"""
    # Create a green-ish image (simulating a leaf)
    img_array = np.random.rand(224, 224, 3) * 100 + 100
    img_array[:, :, 1] += 50  # More green
    img_array = np.clip(img_array, 0, 255).astype(np.uint8)

    # Convert to PIL Image
    img = Image.fromarray(img_array)

    # Convert to bytes
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)

    return img_bytes

def test_single_prediction():
    """Test single image prediction"""
    print("Testing single image prediction...")

    # Create test image
    img_bytes = create_test_image()

    # Make prediction request
    files = {'file': ('test_leaf.jpg', img_bytes, 'image/jpeg')}
    response = requests.post(f"{API_URL}/predict", files=files)

    if response.status_code == 200:
        data = response.json()
        print("✓ Prediction successful")
        print(f"\nPrediction: {data['prediction']}")
        print(f"Confidence: {data['confidence_percentage']}")
        print("\nTop 3 Predictions:")
        for i, pred in enumerate(data['top_predictions'], 1):
            print(f"  {i}. {pred['disease']}: {pred['percentage']}")
        print(f"\nRecommendations:")
        print(f"  Severity: {data['recommendations']['severity']}")
        print(f"  Urgency: {data['recommendations']['urgency']}")
        print(f"  Treatment: {data['recommendations']['treatment']}")
    else:
        print("✗ Prediction failed")
        print(f"Status code: {response.status_code}")
        print(response.text)

    print("-" * 60)

def test_batch_prediction():
    """Test batch prediction with multiple images"""
    print("Testing batch image prediction...")

    # Create multiple test images
    files = []
    for i in range(3):
        img_bytes = create_test_image()
        files.append(('files', (f'test_leaf_{i}.jpg', img_bytes, 'image/jpeg')))

    # Make batch prediction request
    response = requests.post(f"{API_URL}/batch_predict", files=files)

    if response.status_code == 200:
        data = response.json()
        print("✓ Batch prediction successful")
        print(f"Total images processed: {data['total_images']}")
        print("\nResults:")
        for i, result in enumerate(data['results'], 1):
            if result['success']:
                print(f"\n  Image {i}: {result['filename']}")
                print(f"    Prediction: {result['prediction']}")
                print(f"    Confidence: {result['confidence_percentage']}")
            else:
                print(f"\n  Image {i}: {result['filename']}")
                print(f"    Error: {result['error']}")
    else:
        print("✗ Batch prediction failed")
        print(f"Status code: {response.status_code}")
        print(response.text)

    print("-" * 60)

def test_with_real_image(image_path):
    """Test with a real image file"""
    print(f"Testing with real image: {image_path}")

    try:
        with open(image_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{API_URL}/predict", files=files)

        if response.status_code == 200:
            data = response.json()
            print("✓ Prediction successful")
            print(f"\nPrediction: {data['prediction']}")
            print(f"Confidence: {data['confidence_percentage']}")
            print("\nTop 3 Predictions:")
            for i, pred in enumerate(data['top_predictions'], 1):
                print(f"  {i}. {pred['disease']}: {pred['percentage']}")
        else:
            print("✗ Prediction failed")
            print(f"Status code: {response.status_code}")

    except FileNotFoundError:
        print(f"✗ Image file not found: {image_path}")

    print("-" * 60)

def main():
    """Run all tests"""
    print("=" * 60)
    print("Plant Disease Detection API - Test Suite")
    print("=" * 60)
    print()

    try:
        # Test basic endpoints
        test_health_check()
        test_get_classes()

        # Test prediction endpoints
        test_single_prediction()
        test_batch_prediction()

        # Uncomment to test with a real image
        # test_with_real_image('path/to/your/leaf_image.jpg')

        print("\n" + "=" * 60)
        print("All tests completed!")
        print("=" * 60)

    except requests.exceptions.ConnectionError:
        print("\n✗ Connection Error!")
        print("Make sure the API server is running:")
        print("  python app.py")
        print("or")
        print("  uvicorn app:app --reload")

if __name__ == "__main__":
    main()

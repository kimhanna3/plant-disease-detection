"""
Plant Disease Detection using Transfer Learning with ResNet50

This script trains a deep learning model to identify plant diseases from leaf images.
Uses transfer learning with ResNet50 pre-trained on ImageNet.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import classification_report, confusion_matrix
import cv2

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
class Config:
    IMG_SIZE = 224
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.0001
    OUTPUT_DIR = 'output'

    # Plant disease classes (common plant diseases)
    CLASSES = [
        'Healthy',
        'Bacterial_Spot',
        'Early_Blight',
        'Late_Blight',
        'Leaf_Mold',
        'Septoria_Leaf_Spot',
        'Spider_Mites',
        'Target_Spot',
        'Mosaic_Virus',
        'Yellow_Leaf_Curl_Virus'
    ]
    NUM_CLASSES = len(CLASSES)

def create_model(num_classes, input_shape=(224, 224, 3)):
    """
    Create ResNet50 model with transfer learning
    """
    # Load pre-trained ResNet50 model
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )

    # Freeze base model layers
    for layer in base_model.layers[:-10]:  # Unfreeze last 10 layers for fine-tuning
        layer.trainable = False

    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    # Create final model
    model = Model(inputs=base_model.input, outputs=predictions)

    return model

def create_synthetic_data(num_samples=1000):
    """
    Create synthetic dataset for demonstration purposes
    In real scenario, you would use actual plant disease dataset
    (e.g., PlantVillage dataset)
    """
    print("Generating synthetic training data...")

    X_train = np.random.rand(num_samples, Config.IMG_SIZE, Config.IMG_SIZE, 3)
    y_train = np.random.randint(0, Config.NUM_CLASSES, size=num_samples)

    X_val = np.random.rand(num_samples // 5, Config.IMG_SIZE, Config.IMG_SIZE, 3)
    y_val = np.random.randint(0, Config.NUM_CLASSES, size=num_samples // 5)

    # Convert to categorical
    y_train = keras.utils.to_categorical(y_train, Config.NUM_CLASSES)
    y_val = keras.utils.to_categorical(y_val, Config.NUM_CLASSES)

    return X_train, y_train, X_val, y_val

def create_data_generators():
    """
    Create data generators with augmentation
    """
    # Training data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # Validation data (no augmentation, only rescaling)
    val_datagen = ImageDataGenerator(rescale=1./255)

    return train_datagen, val_datagen

def plot_training_history(history, output_dir):
    """
    Plot training and validation accuracy/loss
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[0].set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)

    # Loss plot
    axes[1].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[1].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
    print(f"Saved training history plot to {output_dir}/training_history.png")
    plt.close()

def plot_confusion_matrix(y_true, y_pred, classes, output_dir):
    """
    Plot confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Plant Disease Detection', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    print(f"Saved confusion matrix to {output_dir}/confusion_matrix.png")
    plt.close()

def plot_sample_predictions(model, X_val, y_val, classes, output_dir, num_samples=12):
    """
    Plot sample predictions
    """
    # Get random samples
    indices = np.random.choice(len(X_val), num_samples, replace=False)

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.ravel()

    for idx, sample_idx in enumerate(indices):
        img = X_val[sample_idx]
        true_label = classes[np.argmax(y_val[sample_idx])]

        # Predict
        pred = model.predict(np.expand_dims(img, axis=0), verbose=0)
        pred_label = classes[np.argmax(pred)]
        confidence = np.max(pred) * 100

        # Display
        axes[idx].imshow(img)
        axes[idx].axis('off')

        color = 'green' if true_label == pred_label else 'red'
        axes[idx].set_title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.1f}%',
                           fontsize=10, color=color, fontweight='bold')

    plt.suptitle('Sample Predictions - Plant Disease Detection', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sample_predictions.png'), dpi=300, bbox_inches='tight')
    print(f"Saved sample predictions to {output_dir}/sample_predictions.png")
    plt.close()

def plot_class_distribution(y_data, classes, output_dir, title='Class Distribution'):
    """
    Plot class distribution
    """
    class_counts = np.sum(y_data, axis=0)

    plt.figure(figsize=(14, 6))
    bars = plt.bar(classes, class_counts, color='steelblue', edgecolor='black', linewidth=1.5)
    plt.title(title, fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Disease Class', fontsize=12)
    plt.ylabel('Number of Samples', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'class_distribution.png'), dpi=300, bbox_inches='tight')
    print(f"Saved class distribution to {output_dir}/class_distribution.png")
    plt.close()

def save_model_summary(model, output_dir):
    """
    Save model architecture summary
    """
    with open(os.path.join(output_dir, 'model_summary.txt'), 'w') as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
    print(f"Saved model summary to {output_dir}/model_summary.txt")

def save_training_metrics(history, y_true, y_pred, classes, output_dir):
    """
    Save training metrics and classification report
    """
    # Classification report
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)

    metrics = {
        'final_train_accuracy': float(history.history['accuracy'][-1]),
        'final_val_accuracy': float(history.history['val_accuracy'][-1]),
        'final_train_loss': float(history.history['loss'][-1]),
        'final_val_loss': float(history.history['val_loss'][-1]),
        'classification_report': report,
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    with open(os.path.join(output_dir, 'training_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved training metrics to {output_dir}/training_metrics.json")

    # Save text report
    with open(os.path.join(output_dir, 'classification_report.txt'), 'w') as f:
        f.write("Plant Disease Detection - Classification Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(classification_report(y_true, y_pred, target_names=classes))
        f.write("\n\nTraining Summary:\n")
        f.write("-" * 60 + "\n")
        f.write(f"Final Training Accuracy: {metrics['final_train_accuracy']:.4f}\n")
        f.write(f"Final Validation Accuracy: {metrics['final_val_accuracy']:.4f}\n")
        f.write(f"Final Training Loss: {metrics['final_train_loss']:.4f}\n")
        f.write(f"Final Validation Loss: {metrics['final_val_loss']:.4f}\n")
    print(f"Saved classification report to {output_dir}/classification_report.txt")

def main():
    """
    Main training pipeline
    """
    print("=" * 70)
    print("Plant Disease Detection using ResNet50 Transfer Learning")
    print("=" * 70)
    print()

    # Create output directory
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

    # Create synthetic data (replace with real dataset in production)
    print("Step 1: Preparing dataset...")
    X_train, y_train, X_val, y_val = create_synthetic_data(num_samples=1000)
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Number of classes: {Config.NUM_CLASSES}")
    print()

    # Plot class distribution
    plot_class_distribution(y_train, Config.CLASSES, Config.OUTPUT_DIR,
                           'Training Set - Class Distribution')

    # Create model
    print("Step 2: Building ResNet50 model...")
    model = create_model(Config.NUM_CLASSES)
    print(f"Total parameters: {model.count_params():,}")
    save_model_summary(model, Config.OUTPUT_DIR)
    print()

    # Compile model
    print("Step 3: Compiling model...")
    model.compile(
        optimizer=Adam(learning_rate=Config.LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print("Model compiled successfully!")
    print()

    # Setup callbacks
    callbacks = [
        ModelCheckpoint(
            os.path.join(Config.OUTPUT_DIR, 'best_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]

    # Train model
    print("Step 4: Training model...")
    print(f"Epochs: {Config.EPOCHS}")
    print(f"Batch size: {Config.BATCH_SIZE}")
    print(f"Learning rate: {Config.LEARNING_RATE}")
    print()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=Config.EPOCHS,
        batch_size=Config.BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    print()
    print("Training completed!")
    print()

    # Evaluate model
    print("Step 5: Evaluating model...")
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
    print()

    # Generate predictions for evaluation
    y_pred = model.predict(X_val, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_val, axis=1)

    # Save visualizations
    print("Step 6: Generating visualizations...")
    plot_training_history(history, Config.OUTPUT_DIR)
    plot_confusion_matrix(y_true_classes, y_pred_classes, Config.CLASSES, Config.OUTPUT_DIR)
    plot_sample_predictions(model, X_val, y_val, Config.CLASSES, Config.OUTPUT_DIR)
    print()

    # Save metrics
    print("Step 7: Saving metrics and reports...")
    save_training_metrics(history, y_true_classes, y_pred_classes, Config.CLASSES, Config.OUTPUT_DIR)
    print()

    # Save final model
    model.save(os.path.join(Config.OUTPUT_DIR, 'plant_disease_model.h5'))
    print(f"Saved final model to {Config.OUTPUT_DIR}/plant_disease_model.h5")
    print()

    print("=" * 70)
    print("Training pipeline completed successfully!")
    print(f"All outputs saved to: {Config.OUTPUT_DIR}/")
    print("=" * 70)

if __name__ == "__main__":
    main()

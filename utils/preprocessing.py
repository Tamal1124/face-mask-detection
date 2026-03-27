"""
============================================
Data Preprocessing & Augmentation Module
============================================
Handles:
  - Loading images from the dataset directory
  - Resizing, normalizing, and augmenting images
  - Splitting data into training and testing sets
  - Creating Keras data generators for training
============================================
"""

import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
IMG_SIZE = 224          # MobileNetV2 default input size
BATCH_SIZE = 32         # Training batch size
CATEGORIES = ["with_mask", "without_mask"]


def load_and_preprocess_data(dataset_path, img_size=IMG_SIZE):
    """
    Load images from the dataset directory and preprocess them.
    
    Expected directory structure:
        dataset/
        ├── with_mask/       (images of people wearing masks)
        └── without_mask/    (images of people without masks)
    
    Args:
        dataset_path (str): Path to the dataset root directory
        img_size (int): Target size for resizing images (default: 224)
    
    Returns:
        tuple: (train_X, test_X, train_y, test_y) - Split and preprocessed data
    """
    print("\n" + "=" * 60)
    print("📂 Loading and Preprocessing Dataset...")
    print("=" * 60)
    
    data = []       # Store preprocessed image arrays
    labels = []     # Store corresponding labels
    
    # ── Iterate through each category folder ──
    for category in CATEGORIES:
        category_path = os.path.join(dataset_path, category)
        
        if not os.path.exists(category_path):
            print(f"  ⚠️  Warning: Directory not found → {category_path}")
            continue
        
        image_files = os.listdir(category_path)
        print(f"  📁 {category}: Found {len(image_files)} images")
        
        for img_name in image_files:
            img_path = os.path.join(category_path, img_name)
            
            try:
                # Load image, resize to target dimensions
                image = load_img(img_path, target_size=(img_size, img_size))
                # Convert to numpy array
                image = img_to_array(image)
                # Normalize pixel values to [0, 1] range
                image = image / 255.0
                
                data.append(image)
                labels.append(category)
                
            except Exception as e:
                # Skip corrupted or unreadable images
                print(f"  ❌ Skipped {img_name}: {e}")
                continue
    
    # ── Convert to numpy arrays ──
    data = np.array(data, dtype="float32")
    labels = np.array(labels)
    
    print(f"\n  ✅ Total images loaded: {len(data)}")
    print(f"  📐 Image shape: {data[0].shape}")
    
    # ── Encode labels (one-hot encoding) ──
    lb = LabelBinarizer()
    labels = lb.fit_transform(labels)
    # For binary classification, ensure 2 columns
    if labels.shape[1] == 1:
        labels = np.hstack([1 - labels, labels])
    
    print(f"  🏷️  Classes: {lb.classes_}")
    
    # ── Split into training (80%) and testing (20%) sets ──
    train_X, test_X, train_y, test_y = train_test_split(
        data, labels,
        test_size=0.20,
        stratify=labels,
        random_state=42
    )
    
    print(f"\n  📊 Training samples: {len(train_X)}")
    print(f"  📊 Testing samples:  {len(test_X)}")
    print("=" * 60 + "\n")
    
    return train_X, test_X, train_y, test_y


def create_data_generators(batch_size=BATCH_SIZE):
    """
    Create ImageDataGenerator objects with augmentation for training
    and simple rescaling for validation.
    
    Data augmentation helps prevent overfitting by creating varied
    versions of training images (rotated, flipped, zoomed, etc.)
    
    Args:
        batch_size (int): Number of images per batch
    
    Returns:
        tuple: (train_generator, val_generator) - Keras data generators
    """
    # ── Training data generator with augmentation ──
    train_datagen = ImageDataGenerator(
        rotation_range=20,          # Random rotation up to 20 degrees
        width_shift_range=0.2,      # Horizontal shift up to 20%
        height_shift_range=0.2,     # Vertical shift up to 20%
        shear_range=0.15,           # Shear transformation
        zoom_range=0.15,            # Random zoom up to 15%
        horizontal_flip=True,       # Random horizontal flip
        fill_mode="nearest"         # Fill strategy for new pixels
    )
    
    # ── Validation data generator (no augmentation, only rescaling) ──
    val_datagen = ImageDataGenerator()
    
    return train_datagen, val_datagen


def get_class_labels():
    """
    Returns the class label mapping.
    
    Returns:
        dict: {0: 'With Mask', 1: 'Without Mask'}
    """
    return {0: "With Mask", 1: "Without Mask"}

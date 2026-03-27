"""
============================================================
🎓 Face Mask Detection - Model Training Script
============================================================
This script trains a MobileNetV2-based CNN model to classify
faces as "With Mask" or "Without Mask".

Architecture:
  - Base: MobileNetV2 (pre-trained on ImageNet) → Transfer Learning
  - Head: GlobalAveragePooling → Dense(128) → Dropout → Dense(2)

Usage:
  python train.py --dataset dataset/ --epochs 10 --batch-size 32

Output:
  - Trained model saved as 'mask_detector_model.h5'
  - Training history plots in 'outputs/' directory
  - Confusion matrix in 'outputs/' directory
============================================================
"""

import os
import sys
import argparse
import shutil
import random
import numpy as np

# ── TensorFlow / Keras imports ──
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF info messages
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    AveragePooling2D, Dropout, Flatten, Dense, Input
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Local utility imports ──
from utils.visualization import plot_training_history, plot_confusion_matrix


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
LEARNING_RATE = 1e-4       # Initial learning rate (low for fine-tuning)
DEFAULT_EPOCHS = 10        # Number of training epochs
DEFAULT_BATCH_SIZE = 32    # Batch size for training
MODEL_SAVE_PATH = "mask_detector_model.h5"
IMG_SIZE = 224             # MobileNetV2 default input size
MAX_IMAGES_PER_CLASS = 2000  # Limit images to avoid memory issues


def prepare_split_dataset(dataset_path, output_path="dataset_split", max_per_class=MAX_IMAGES_PER_CLASS):
    """
    Create a train/val split from the flat dataset directory.
    Uses symbolic copies to avoid duplicating data.
    
    Args:
        dataset_path (str): Path to original dataset (with_mask, without_mask)
        output_path (str): Path for the split dataset
        max_per_class (int): Maximum images per class (to limit memory usage)
    
    Returns:
        tuple: (train_dir, val_dir)
    """
    print("\n" + "=" * 60)
    print("📂 Preparing Train/Validation Split...")
    print("=" * 60)
    
    train_dir = os.path.join(output_path, "train")
    val_dir = os.path.join(output_path, "val")
    
    # Clean up previous split
    if os.path.exists(output_path):
        shutil.rmtree(output_path)
    
    categories = ["with_mask", "without_mask"]
    
    for cat in categories:
        src_dir = os.path.join(dataset_path, cat)
        if not os.path.exists(src_dir):
            print(f"  ⚠️  Category not found: {src_dir}")
            continue
        
        # Get all image files
        all_images = [f for f in os.listdir(src_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        # Shuffle and limit
        random.shuffle(all_images)
        all_images = all_images[:max_per_class]
        
        # 80/20 split
        split_idx = int(len(all_images) * 0.8)
        train_images = all_images[:split_idx]
        val_images = all_images[split_idx:]
        
        # Create directories
        os.makedirs(os.path.join(train_dir, cat), exist_ok=True)
        os.makedirs(os.path.join(val_dir, cat), exist_ok=True)
        
        # Copy files
        for img in train_images:
            shutil.copy2(os.path.join(src_dir, img), os.path.join(train_dir, cat, img))
        for img in val_images:
            shutil.copy2(os.path.join(src_dir, img), os.path.join(val_dir, cat, img))
        
        print(f"  📁 {cat}: {len(train_images)} train / {len(val_images)} val")
    
    print("=" * 60 + "\n")
    return train_dir, val_dir


def build_model(img_size=IMG_SIZE):
    """
    Build the face mask detection model using Transfer Learning.
    
    Architecture:
      1. MobileNetV2 base (frozen) → Feature extraction
      2. AveragePooling2D → Spatial reduction
      3. Flatten → 1D vector
      4. Dense(128, ReLU) → Task-specific features
      5. Dropout(0.5) → Regularization
      6. Dense(2, Softmax) → Classification
    
    Args:
        img_size (int): Input image size (default: 224)
    
    Returns:
        tensorflow.keras.Model: Compiled model ready for training
    """
    print("\n" + "=" * 60)
    print("🏗️  Building MobileNetV2 Model...")
    print("=" * 60)
    
    # ── Step 1: Load MobileNetV2 base (without classification head) ──
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_tensor=Input(shape=(img_size, img_size, 3))
    )
    
    # ── Step 2: Build custom classification head ──
    head_model = base_model.output
    head_model = AveragePooling2D(pool_size=(7, 7))(head_model)
    head_model = Flatten(name="flatten")(head_model)
    head_model = Dense(128, activation="relu")(head_model)
    head_model = Dropout(0.5)(head_model)
    head_model = Dense(2, activation="softmax")(head_model)
    
    # ── Step 3: Combine base + head ──
    model = Model(inputs=base_model.input, outputs=head_model)
    
    # ── Step 4: Freeze base model layers ──
    for layer in base_model.layers:
        layer.trainable = False
    
    # ── Step 5: Compile ──
    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=LEARNING_RATE),
        metrics=["accuracy"]
    )
    
    total_params = model.count_params()
    trainable_params = sum([np.prod(v.shape) for v in model.trainable_weights])
    print(f"\n  📐 Input shape:       ({img_size}, {img_size}, 3)")
    print(f"  📊 Total parameters:  {total_params:,}")
    print(f"  🔧 Trainable params:  {trainable_params:,}")
    print(f"  ❄️  Frozen params:     {total_params - trainable_params:,}")
    print("=" * 60 + "\n")
    
    return model


def main():
    """
    Main training pipeline:
      1. Parse arguments
      2. Prepare dataset split
      3. Build model
      4. Train with data augmentation
      5. Evaluate and save
    """
    parser = argparse.ArgumentParser(description="Train Face Mask Detection Model")
    parser.add_argument("-d", "--dataset", type=str, default="dataset",
                        help="Path to the dataset directory (default: dataset/)")
    parser.add_argument("-e", "--epochs", type=int, default=DEFAULT_EPOCHS,
                        help=f"Number of training epochs (default: {DEFAULT_EPOCHS})")
    parser.add_argument("-b", "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Training batch size (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("-m", "--model", type=str, default=MODEL_SAVE_PATH,
                        help=f"Path to save the trained model (default: {MODEL_SAVE_PATH})")
    parser.add_argument("--max-images", type=int, default=MAX_IMAGES_PER_CLASS,
                        help=f"Max images per class (default: {MAX_IMAGES_PER_CLASS})")
    
    args = parser.parse_args()
    model_save_path = args.model
    
    print("\n" + "🎭" * 30)
    print("  FACE MASK DETECTION - MODEL TRAINING")
    print("🎭" * 30)
    
    # ── Step 1: Verify dataset ──
    if not os.path.exists(args.dataset):
        print(f"\n❌ Error: Dataset directory not found: {args.dataset}")
        print(f"   Run: python download_dataset.py")
        return
    
    # ── Step 2: Prepare train/val split ──
    train_dir, val_dir = prepare_split_dataset(
        args.dataset, max_per_class=args.max_images
    )
    
    # ── Step 3: Create data generators (flow from directory) ──
    # This loads images in batches → memory efficient!
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,        # Normalize pixels to [0, 1]
        rotation_range=20,           # Random rotation
        width_shift_range=0.2,       # Horizontal shift
        height_shift_range=0.2,      # Vertical shift
        shear_range=0.15,            # Shear
        zoom_range=0.15,             # Zoom
        horizontal_flip=True,        # Flip
        fill_mode="nearest"
    )
    
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0          # Only normalize for validation
    )
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=args.batch_size,
        class_mode="categorical",
        shuffle=True
    )
    
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=args.batch_size,
        class_mode="categorical",
        shuffle=False
    )
    
    print(f"\n  📋 Class mapping: {train_generator.class_indices}")
    
    # ── Step 4: Build the model ──
    model = build_model(img_size=IMG_SIZE)
    
    # ── Step 5: Define callbacks ──
    callbacks = [
        ModelCheckpoint(
            model_save_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            verbose=1,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # ── Step 6: Train ──
    print("\n" + "=" * 60)
    print("🚀 Starting Model Training...")
    print(f"   Epochs: {args.epochs}  |  Batch Size: {args.batch_size}")
    print("=" * 60 + "\n")
    
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // args.batch_size,
        validation_data=val_generator,
        validation_steps=val_generator.samples // args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks
    )
    
    # ── Step 7: Evaluate ──
    print("\n" + "=" * 60)
    print("📈 Evaluating Model...")
    print("=" * 60)
    
    loss, accuracy = model.evaluate(val_generator, verbose=0)
    print(f"\n  🎯 Validation Accuracy: {accuracy:.4f} ({accuracy:.1%})")
    print(f"  📉 Validation Loss:     {loss:.4f}")
    
    # ── Step 8: Save visualizations ──
    os.makedirs("outputs", exist_ok=True)
    plot_training_history(history, output_dir="outputs")
    
    # ── For confusion matrix, get predictions ──
    val_generator.reset()
    predictions = model.predict(val_generator, steps=val_generator.samples // args.batch_size + 1)
    pred_labels = np.argmax(predictions[:val_generator.samples], axis=1)
    true_labels = val_generator.classes
    
    # Plot confusion matrix manually
    from sklearn.metrics import confusion_matrix, classification_report
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    class_names = list(train_generator.class_indices.keys())
    cm = confusion_matrix(true_labels, pred_labels)
    
    print("\n" + "=" * 60)
    print("📋 Classification Report:")
    print("=" * 60)
    print(classification_report(true_labels, pred_labels, target_names=class_names))
    
    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix", fontsize=16, fontweight="bold")
    plt.colorbar(im, ax=ax)
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, fontsize=12)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names, fontsize=12)
    
    import itertools
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, format(cm[i, j], "d"),
                horizontalalignment="center", fontsize=18, fontweight="bold",
                color="white" if cm[i, j] > thresh else "black")
    
    ax.set_ylabel("True Label", fontsize=13)
    ax.set_xlabel("Predicted Label", fontsize=13)
    plt.tight_layout()
    cm_path = os.path.join("outputs", "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Confusion matrix saved → {cm_path}")
    
    # ── Step 9: Save model ──
    model.save(model_save_path)
    print(f"\n  💾 Model saved → {model_save_path}")
    
    # ── Final summary ──
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"  Model:             {model_save_path}")
    print(f"  Validation Acc:    {accuracy:.1%}")
    print(f"  Training Plots:    outputs/training_history.png")
    print(f"  Confusion Matrix:  outputs/confusion_matrix.png")
    print(f"\n  🎬 Next step: Run detection with:")
    print(f"     python detect.py --model {model_save_path}")
    print("=" * 60 + "\n")
    
    # ── Cleanup split directory ──
    shutil.rmtree("dataset_split", ignore_errors=True)


if __name__ == "__main__":
    main()

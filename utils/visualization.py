"""
============================================
Visualization Module
============================================
Handles:
  - Plotting training/validation accuracy curves
  - Plotting training/validation loss curves
  - Generating confusion matrix visualizations
  - Saving all plots as high-quality images
============================================
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (works without display)
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import itertools


def plot_training_history(history, output_dir="outputs"):
    """
    Plot and save training metrics (accuracy and loss) over epochs.
    
    Creates two subplots:
      1. Training vs Validation Accuracy
      2. Training vs Validation Loss
    
    Args:
        history: Keras training history object
        output_dir (str): Directory to save the plot
    
    Returns:
        str: Path to the saved plot image
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # ── Extract metrics from history ──
    epochs = range(1, len(history.history["accuracy"]) + 1)
    train_acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    train_loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    
    # ── Create figure with two subplots ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Face Mask Detection - Training Metrics", fontsize=16, fontweight="bold")
    
    # ── Subplot 1: Accuracy ──
    ax1.plot(epochs, train_acc, "b-o", label="Training Accuracy", linewidth=2, markersize=4)
    ax1.plot(epochs, val_acc, "r-s", label="Validation Accuracy", linewidth=2, markersize=4)
    ax1.set_title("Model Accuracy", fontsize=14)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.legend(loc="lower right", fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])
    
    # ── Subplot 2: Loss ──
    ax2.plot(epochs, train_loss, "b-o", label="Training Loss", linewidth=2, markersize=4)
    ax2.plot(epochs, val_loss, "r-s", label="Validation Loss", linewidth=2, markersize=4)
    ax2.set_title("Model Loss", fontsize=14)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Loss", fontsize=12)
    ax2.legend(loc="upper right", fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # ── Save the plot ──
    plot_path = os.path.join(output_dir, "training_history.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"  📊 Training history plot saved → {plot_path}")
    return plot_path


def plot_confusion_matrix(model, test_X, test_y, class_names=None, output_dir="outputs"):
    """
    Generate and save a confusion matrix visualization.
    
    Args:
        model: Trained Keras model
        test_X: Test images (numpy array)
        test_y: True labels (one-hot encoded)
        class_names (list): Names of classes (default: ['With Mask', 'Without Mask'])
        output_dir (str): Directory to save the plot
    
    Returns:
        str: Path to the saved confusion matrix image
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if class_names is None:
        class_names = ["With Mask", "Without Mask"]
    
    # ── Get predictions ──
    predictions = model.predict(test_X, batch_size=32)
    pred_labels = np.argmax(predictions, axis=1)
    true_labels = np.argmax(test_y, axis=1)
    
    # ── Compute confusion matrix ──
    cm = confusion_matrix(true_labels, pred_labels)
    
    # ── Print classification report ──
    print("\n" + "=" * 60)
    print("📋 Classification Report:")
    print("=" * 60)
    print(classification_report(true_labels, pred_labels, target_names=class_names))
    
    # ── Plot confusion matrix ──
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Color map
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix", fontsize=16, fontweight="bold", pad=15)
    plt.colorbar(im, ax=ax)
    
    # Axis labels
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, fontsize=12)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names, fontsize=12)
    
    # Add text annotations in each cell
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, format(cm[i, j], "d"),
                horizontalalignment="center",
                fontsize=18, fontweight="bold",
                color="white" if cm[i, j] > thresh else "black")
    
    ax.set_ylabel("True Label", fontsize=13)
    ax.set_xlabel("Predicted Label", fontsize=13)
    plt.tight_layout()
    
    # ── Save the plot ──
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"  📊 Confusion matrix saved → {cm_path}")
    return cm_path

# 🎭 Face Mask Detection System

> **AI-Powered Real-Time Face Mask Detection using Deep Learning & Computer Vision**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-orange.svg)](https://tensorflow.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.7%2B-green.svg)](https://opencv.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red.svg)](https://streamlit.io)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [Dataset Preparation](#-dataset-preparation)
- [Training the Model](#-training-the-model)
- [Real-Time Detection](#-real-time-detection)
- [Streamlit GUI](#-streamlit-gui)
- [How It Works](#-how-it-works)
- [Results](#-results)
- [Troubleshooting](#-troubleshooting)
- [Dependencies](#-dependencies)

---

## 🌟 Overview

This project implements a **complete end-to-end Face Mask Detection System** that can detect whether a person is wearing a face mask in real-time using a webcam, video file, or uploaded images.

The system uses **Transfer Learning with MobileNetV2** (pre-trained on ImageNet) as the backbone for feature extraction, making it both accurate and efficient enough for real-time inference.

### Why MobileNetV2?

| Feature | Benefit |
|---------|---------|
| **Lightweight** | Only ~3.4M parameters → fast inference |
| **Pre-trained** | ImageNet knowledge → excellent accuracy even with small datasets |
| **Efficient** | Depthwise convolutions → ideal for real-time applications |
| **Proven** | Widely used in mobile and edge deployment |

---

## ✨ Features

### Core Features
- ✅ **Transfer Learning** with MobileNetV2 for high accuracy (>95%)
- ✅ **Real-Time Detection** via webcam using OpenCV
- ✅ **Video File Processing** with annotated output
- ✅ **Data Augmentation** to prevent overfitting
- ✅ **Training Visualization** (accuracy/loss curves, confusion matrix)

### Bonus Features
- 🎯 **Mask Compliance Counter** - Tracks overall compliance percentage
- 💾 **Auto-Save No-Mask Frames** - Automatically captures violations
- 🎥 **Video File Support** - Process pre-recorded videos
- 📊 **Live Statistics Dashboard** - Real-time metrics overlay
- 🚨 **Alert System** - "WEAR MASK!" banner when violations detected

### GUI Features (Streamlit)
- 🖥️ **Modern Web Interface** with premium dark theme
- 📷 **Image Upload** - Single image detection
- 🎥 **Video Upload** - Video processing with progress
- 📹 **Live Webcam** - Real-time browser-based detection
- 📊 **Interactive Dashboard** - Beautiful metric cards and charts

---

## 🏗️ Architecture

```
Input Image (224×224×3)
         │
         ▼
┌─────────────────────────┐
│   MobileNetV2 Base      │  ← Pre-trained on ImageNet (FROZEN)
│   (Feature Extraction)  │     Extracts powerful visual features
│   ~2.2M parameters      │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   AveragePooling2D      │  ← Reduces spatial dimensions (7×7)
│   (7, 7)                │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Flatten               │  ← Converts 2D features to 1D vector
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Dense(128, ReLU)      │  ← Learns mask-specific patterns
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Dropout(0.5)          │  ← Prevents overfitting
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Dense(2, Softmax)     │  ← Output: [With Mask, Without Mask]
└─────────────────────────┘
```

### Detection Pipeline

```
Webcam/Video → Face Detection (Haar/DNN) → Face ROI Extraction
                                                    │
                                                    ▼
                                           MobileNetV2 Model
                                                    │
                                                    ▼
                                          Classification Result
                                                    │
                                                    ▼
                              Annotated Frame (Bounding Boxes + Labels)
```

---

## 📁 Project Structure

```
face_mask_detection/
│
├── 📂 dataset/                    # Training dataset (download separately)
│   ├── with_mask/                 #   Images of people wearing masks
│   └── without_mask/              #   Images of people without masks
│
├── 📂 utils/                      # Utility modules
│   ├── __init__.py                #   Package initializer
│   ├── preprocessing.py           #   Data loading, augmentation, splitting
│   ├── visualization.py           #   Training plots & confusion matrix
│   └── face_detector.py           #   Face detection (Haar/DNN)
│
├── 📂 outputs/                    # Generated during training
│   ├── training_history.png       #   Accuracy & loss curves
│   └── confusion_matrix.png       #   Confusion matrix plot
│
├── 📂 detected_no_mask/           # Auto-saved violation frames
│
├── 🐍 train.py                   # Model training script
├── 🐍 detect.py                  # Real-time detection (OpenCV)
├── 🐍 app.py                     # Streamlit web GUI
├── 🐍 download_dataset.py        # Dataset download helper
├── 🧠 mask_detector_model.h5     # Saved trained model
├── 📋 requirements.txt           # Python dependencies
└── 📖 README.md                  # This file
```

---

## 🚀 Setup & Installation

### Prerequisites
- **Python 3.8+** (recommended: 3.9 or 3.10)
- **pip** package manager
- **Webcam** (for real-time detection)
- **GPU** (optional, but recommended for training)

### Step-by-Step Installation

```bash
# 1. Navigate to the project directory
cd face_mask_detection

# 2. Create a virtual environment (recommended)
python -m venv venv

# 3. Activate the virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
# source venv/bin/activate

# 4. Install all dependencies
pip install -r requirements.txt

# 5. Verify installation
python -c "import tensorflow; print(f'TensorFlow {tensorflow.__version__}')"
python -c "import cv2; print(f'OpenCV {cv2.__version__}')"
```

### GPU Support (Optional)

For faster training with NVIDIA GPU:
```bash
pip install tensorflow[and-cuda]
```

---

## 📥 Dataset Preparation

### Option 1: Kaggle API (Automated)

```bash
# Setup Kaggle credentials first
# Visit: kaggle.com → Account → Create New API Token
# Place kaggle.json in ~/.kaggle/ or C:\Users\<username>\.kaggle\

python download_dataset.py
# Choose option 1
```

### Option 2: Manual Download

1. Visit: [Face Mask 12K Images Dataset](https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset)
2. Download the dataset ZIP file
3. Extract and organize into this structure:

```
dataset/
├── with_mask/           # ~6,000 images
│   ├── image001.jpg
│   ├── image002.jpg
│   └── ...
└── without_mask/        # ~6,000 images
    ├── image001.jpg
    ├── image002.jpg
    └── ...
```

### Option 3: Create Structure Only

```bash
python download_dataset.py
# Choose option 2 (creates empty folders for you to fill)
```

---

## 🎓 Training the Model

### Basic Training

```bash
python train.py --dataset dataset/
```

### Training with Custom Parameters

```bash
# Full customization
python train.py \
  --dataset dataset/ \
  --epochs 30 \
  --batch-size 16 \
  --model my_model.h5
```

### Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset`, `-d` | `dataset/` | Path to dataset directory |
| `--epochs`, `-e` | `20` | Number of training epochs |
| `--batch-size`, `-b` | `32` | Batch size for training |
| `--model`, `-m` | `mask_detector_model.h5` | Output model path |

### Training Features

1. **Data Augmentation**: Random rotation, shift, zoom, flip
2. **Transfer Learning**: MobileNetV2 with frozen base layers
3. **Callbacks**:
   - `ModelCheckpoint` → Saves best model automatically
   - `EarlyStopping` → Stops if no improvement for 7 epochs
   - `ReduceLROnPlateau` → Reduces learning rate when stuck
4. **Outputs**:
   - `mask_detector_model.h5` → Trained model
   - `outputs/training_history.png` → Accuracy & loss plots
   - `outputs/confusion_matrix.png` → Confusion matrix

### Expected Training Output

```
🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭
  FACE MASK DETECTION - MODEL TRAINING
🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭🎭

============================================================
📂 Loading and Preprocessing Dataset...
  📁 with_mask: Found 5881 images
  📁 without_mask: Found 5884 images
  ✅ Total images loaded: 11765
  📊 Training samples: 9412
  📊 Testing samples:  2353

🏗️ Building MobileNetV2 Model...
  📐 Input shape:       (224, 224, 3)
  📊 Total parameters:  2,422,210
  🔧 Trainable params:  164,226

🚀 Starting Model Training...
Epoch 1/20 - accuracy: 0.92 - val_accuracy: 0.97
Epoch 2/20 - accuracy: 0.97 - val_accuracy: 0.98
...

📈 Evaluating Model:
  🎯 Test Accuracy: 0.9874 (98.7%)
  📉 Test Loss:     0.0412

✅ TRAINING COMPLETE!
```

---

## 🎬 Real-Time Detection

### Webcam Detection

```bash
python detect.py
```

### Video File Detection

```bash
python detect.py --source path/to/video.mp4
```

### Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--source`, `-s` | `0` (webcam) | Camera index or video file path |
| `--model`, `-m` | `mask_detector_model.h5` | Path to trained model |
| `--face-method`, `-f` | `haar` | Face detection: `haar` or `dnn` |

### Keyboard Controls

| Key | Action |
|-----|--------|
| `q` or `ESC` | Quit detection |
| `s` | Save current frame |

### Detection Features

- 🟢 **Green bounding box** → Person wearing mask
- 🔴 **Red bounding box** → Person NOT wearing mask
- 📊 **Confidence score** displayed on each detection
- 📈 **Real-time FPS counter** and compliance stats
- 🚨 **Alert banner**: "⚠ WEAR MASK!" when violation detected
- 💾 **Auto-saves** frames with no-mask detections to `detected_no_mask/`

---

## 🖥️ Streamlit GUI

### Launch the GUI

```bash
streamlit run app.py
```

This opens a web interface at `http://localhost:8501` with:

### Three Detection Modes

1. **📷 Image Upload** - Upload a single image for detection
   - Drag & drop support
   - Instant results with metric cards
   - Compliance percentage calculation

2. **🎥 Video Upload** - Upload a video file for processing
   - Progress bar tracking
   - Live statistics updates
   - Final compliance report

3. **📹 Live Webcam** - Real-time detection in the browser
   - Live video feed
   - Real-time statistics
   - Alert banner system

### GUI Features
- 🎨 Premium dark theme with gradient backgrounds
- 📊 Beautiful metric cards (green/red/blue indicators)
- 🚨 Pulsing alert banner for violations
- 📋 Detailed per-face detection results
- 📈 Overall compliance percentage tracker

---

## 🧠 How It Works

### Step 1: Face Detection
The system first detects all faces in the frame using **Haar Cascade** (default) or **DNN-based** face detector.

```python
# Haar Cascade - Simple, fast, built into OpenCV
cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
faces = cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5)
```

### Step 2: Face ROI Extraction
Each detected face is cropped, padded slightly, resized to 224×224, and normalized.

```python
face = frame[y:y+h, x:x+w]           # Crop face region
face = cv2.resize(face, (224, 224))    # Resize to model input
face = face / 255.0                    # Normalize to [0, 1]
face = np.expand_dims(face, axis=0)    # Add batch dimension
```

### Step 3: Classification
The preprocessed face is passed through the MobileNetV2 model for classification.

```python
prediction = model.predict(face)       # [prob_mask, prob_no_mask]
class_idx = np.argmax(prediction)      # 0 = mask, 1 = no mask
confidence = prediction[class_idx]     # Confidence score
```

### Step 4: Visualization
Results are drawn on the original frame with colored bounding boxes and labels.

```python
color = (0, 200, 0) if mask else (0, 0, 255)  # Green/Red
cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
cv2.putText(frame, f"{label}: {conf:.1%}", ...)
```

---

## 📊 Results

### Expected Performance

| Metric | Value |
|--------|-------|
| Training Accuracy | ~99% |
| Validation Accuracy | ~98-99% |
| Test Accuracy | ~97-99% |
| Inference Speed | ~15-30 FPS (CPU) |
| Model Size | ~9 MB |

### Training Curves

After training, check `outputs/training_history.png` for accuracy and loss curves.

### Confusion Matrix

Check `outputs/confusion_matrix.png` for the detailed classification breakdown.

---

## 🔧 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: tensorflow` | `pip install tensorflow` |
| `Could not open webcam` | Check camera permissions, try `--source 1` |
| `Model not found` | Train the model first: `python train.py` |
| `Out of Memory (GPU)` | Reduce batch size: `--batch-size 8` |
| `Dataset not found` | Run `python download_dataset.py` |
| `Low accuracy` | Increase epochs, check dataset quality |
| `Slow inference` | Reduce image resolution, use GPU |

### Performance Tips

1. **Use GPU for training** - 10x faster than CPU
2. **Use Haar Cascade** for faster face detection
3. **Reduce batch size** if running out of memory
4. **Close other apps** to free up RAM/VRAM

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| TensorFlow | ≥2.10 | Deep learning framework |
| Keras | ≥2.10 | High-level neural network API |
| OpenCV | ≥4.7 | Computer vision & webcam |
| NumPy | ≥1.23 | Numerical computing |
| Matplotlib | ≥3.6 | Plotting & visualization |
| scikit-learn | ≥1.2 | Data splitting & metrics |
| Pillow | ≥9.3 | Image processing |
| imutils | ≥0.5.4 | Image utility functions |
| Streamlit | ≥1.28 | Web GUI framework |

---

## 📝 Quick Reference

```bash
# Install dependencies
pip install -r requirements.txt

# Download dataset
python download_dataset.py

# Train the model
python train.py --dataset dataset/ --epochs 20

# Run webcam detection
python detect.py

# Run video detection
python detect.py --source video.mp4

# Launch GUI
streamlit run app.py
```

---

## 📜 License

This project is for educational purposes. Built for SIH (Smart India Hackathon) preparation.

---

<p align="center">
  <b>Built with ❤️ using TensorFlow, OpenCV & Streamlit</b>
</p>

"""
============================================
Face Detection Module
============================================
Handles:
  - Face detection using OpenCV DNN (Caffe model)
  - Face detection using Haar Cascade (fallback)
  - Extracting face ROIs (Regions of Interest)
  - Drawing bounding boxes with labels
============================================
"""

import os
import cv2
import numpy as np


class FaceDetector:
    """
    Face detection wrapper supporting both DNN-based and 
    Haar Cascade-based detection methods.
    
    DNN-based detection is more accurate but requires model files.
    Haar Cascade is simpler and works out of the box with OpenCV.
    
    Usage:
        detector = FaceDetector(method="haar")
        faces = detector.detect_faces(frame)
    """
    
    def __init__(self, method="haar", confidence_threshold=0.5):
        """
        Initialize the face detector.
        
        Args:
            method (str): Detection method - "dnn" or "haar"
            confidence_threshold (float): Minimum confidence for DNN detection (0-1)
        """
        self.method = method
        self.confidence_threshold = confidence_threshold
        self.net = None
        self.cascade = None
        
        if method == "dnn":
            self._load_dnn_model()
        else:
            self._load_haar_cascade()
    
    def _load_dnn_model(self):
        """
        Load the pre-trained Caffe face detection DNN model.
        
        Downloads required files if not present:
          - deploy.prototxt (model architecture)
          - res10_300x300_ssd_iter_140000.caffemodel (pre-trained weights)
        """
        model_dir = os.path.join(os.path.dirname(__file__), "..", "face_detector_model")
        prototxt_path = os.path.join(model_dir, "deploy.prototxt")
        weights_path = os.path.join(model_dir, "res10_300x300_ssd_iter_140000.caffemodel")
        
        if os.path.exists(prototxt_path) and os.path.exists(weights_path):
            self.net = cv2.dnn.readNetFromCaffe(prototxt_path, weights_path)
            print("  ✅ DNN face detector loaded successfully")
        else:
            print("  ⚠️  DNN model files not found. Falling back to Haar Cascade.")
            print(f"     Expected files in: {model_dir}")
            print(f"     - deploy.prototxt")
            print(f"     - res10_300x300_ssd_iter_140000.caffemodel")
            self.method = "haar"
            self._load_haar_cascade()
    
    def _load_haar_cascade(self):
        """
        Load OpenCV's built-in Haar Cascade for frontal face detection.
        This works out of the box with any OpenCV installation.
        """
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.cascade.empty():
            raise RuntimeError("❌ Failed to load Haar Cascade classifier!")
        
        print("  ✅ Haar Cascade face detector loaded successfully")
    
    def detect_faces(self, frame):
        """
        Detect faces in a given frame/image.
        
        Args:
            frame (numpy.ndarray): Input BGR image
        
        Returns:
            list: List of face bounding boxes as (x, y, w, h) tuples
        """
        if self.method == "dnn" and self.net is not None:
            return self._detect_dnn(frame)
        else:
            return self._detect_haar(frame)
    
    def _detect_dnn(self, frame):
        """
        Detect faces using DNN (Deep Neural Network) method.
        More accurate than Haar Cascade, especially for angled faces.
        
        Args:
            frame (numpy.ndarray): Input BGR image
        
        Returns:
            list: List of (x, y, w, h) tuples for detected faces
        """
        h, w = frame.shape[:2]
        
        # Create blob from image (preprocessing for DNN)
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),  # Resize to model input size
            1.0,                             # Scale factor
            (300, 300),                      # Spatial size
            (104.0, 177.0, 123.0)            # Mean subtraction values
        )
        
        self.net.setInput(blob)
        detections = self.net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            # Filter out weak detections
            if confidence >= self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")
                
                # Ensure bounding box is within frame bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)
                
                # Convert (x1,y1,x2,y2) to (x,y,w,h) format
                faces.append((x1, y1, x2 - x1, y2 - y1))
        
        return faces
    
    def _detect_haar(self, frame):
        """
        Detect faces using Haar Cascade method.
        Simpler and faster, but less accurate for varied angles.
        
        Args:
            frame (numpy.ndarray): Input BGR image
        
        Returns:
            list: List of (x, y, w, h) tuples for detected faces
        """
        # Convert to grayscale (required for Haar Cascade)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces with tuned parameters
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,    # Image scale reduction at each level
            minNeighbors=5,     # Min neighbors for robust detection
            minSize=(60, 60),   # Minimum face size to detect
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Convert from numpy array to list of tuples
        return [(x, y, w, h) for (x, y, w, h) in faces]
    
    @staticmethod
    def extract_face_roi(frame, bbox, target_size=(224, 224)):
        """
        Extract and preprocess a face region of interest (ROI) 
        for mask classification.
        
        Args:
            frame (numpy.ndarray): Input BGR image
            bbox (tuple): Bounding box as (x, y, w, h)
            target_size (tuple): Target size for the ROI (default: 224x224)
        
        Returns:
            numpy.ndarray: Preprocessed face ROI ready for model input
        """
        x, y, w, h = bbox
        
        # Extract face region with some padding
        pad = int(0.1 * max(w, h))  # 10% padding around face
        y1 = max(0, y - pad)
        y2 = min(frame.shape[0], y + h + pad)
        x1 = max(0, x - pad)
        x2 = min(frame.shape[1], x + w + pad)
        
        face = frame[y1:y2, x1:x2]
        
        # Check if face region is valid
        if face.size == 0:
            return None
        
        # Convert BGR to RGB (model was trained on RGB images)
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        # Resize to model input size
        face = cv2.resize(face, target_size)
        # Normalize pixel values to [0, 1]
        face = face.astype("float32") / 255.0
        # Add batch dimension: (224, 224, 3) → (1, 224, 224, 3)
        face = np.expand_dims(face, axis=0)
        
        return face
    
    @staticmethod
    def draw_detection(frame, bbox, label, confidence, color):
        """
        Draw a bounding box with label and confidence score on the frame.
        
        Args:
            frame (numpy.ndarray): Input BGR image (modified in-place)
            bbox (tuple): Bounding box as (x, y, w, h)
            label (str): Class label ("With Mask" or "Without Mask")
            confidence (float): Prediction confidence (0-1)
            color (tuple): BGR color for the bounding box
        """
        x, y, w, h = bbox
        
        # Draw bounding box (rectangle)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        # Prepare label text with confidence
        text = f"{label}: {confidence:.1%}"
        
        # Calculate text size for background rectangle
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        
        # Draw filled rectangle behind text for readability
        cv2.rectangle(frame, (x, y - text_h - 12), (x + text_w + 8, y), color, -1)
        
        # Draw text
        cv2.putText(frame, text, (x + 4, y - 6), font, font_scale, (255, 255, 255), thickness)
        
        return frame

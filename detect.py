"""
============================================================
🎬 Face Mask Detection - Real-Time Detection Script
============================================================
This script performs real-time face mask detection using:
  - A pre-trained mask classification model (MobileNetV2)
  - OpenCV for webcam/video capture
  - Haar Cascade or DNN for face detection

Features:
  - Live webcam feed with mask detection
  - Video file input support
  - Bounding boxes: Green (mask) / Red (no mask)
  - Confidence score display
  - Mask compliance percentage counter
  - Automatic saving of "no mask" detected frames
  - Alert text: "⚠️ WEAR MASK!" for no-mask detections

Usage:
  python detect.py                           # Webcam (default)
  python detect.py --source video.mp4        # Video file
  python detect.py --model custom_model.h5   # Custom model

Controls:
  Press 'q' or ESC → Quit
  Press 's'        → Save current frame
============================================================
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF info messages
import sys
import time
import argparse
import cv2
import numpy as np
from datetime import datetime

# ── TensorFlow import ──
from tensorflow.keras.models import load_model

# ── Local utility imports ──
from utils.face_detector import FaceDetector


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
MODEL_PATH = "mask_detector_model.h5"
IMG_SIZE = 224
LABELS = {0: "With Mask", 1: "Without Mask"}
COLORS = {
    "With Mask": (0, 200, 0),       # Green (BGR)
    "Without Mask": (0, 0, 255),    # Red (BGR)
}

# ── Directories for saving detections ──
SAVE_DIR = "detected_no_mask"


class MaskDetector:
    """
    Real-time face mask detection system.
    
    Combines face detection (Haar/DNN) with mask classification 
    (MobileNetV2) for real-time inference on webcam or video input.
    """
    
    def __init__(self, model_path=MODEL_PATH, face_method="haar"):
        """
        Initialize the mask detection system.
        
        Args:
            model_path (str): Path to the trained mask detection model
            face_method (str): Face detection method - "haar" or "dnn"
        """
        print("\n" + "=" * 60)
        print("🎭 Initializing Face Mask Detection System...")
        print("=" * 60)
        
        # ── Load the trained mask classification model ──
        if not os.path.exists(model_path):
            print(f"\n❌ Error: Model not found at '{model_path}'")
            print(f"   Please train the model first: python train.py")
            sys.exit(1)
        
        print(f"  📦 Loading model: {model_path}")
        self.model = load_model(model_path)
        print(f"  ✅ Model loaded successfully!")
        
        # ── Initialize face detector ──
        self.face_detector = FaceDetector(method=face_method)
        
        # ── Statistics tracking ──
        self.total_detections = 0
        self.mask_detections = 0
        self.no_mask_detections = 0
        self.fps_counter = 0
        self.fps = 0
        self.fps_start_time = time.time()
        
        # ── Create save directory ──
        os.makedirs(SAVE_DIR, exist_ok=True)
        
        print("=" * 60 + "\n")
    
    def classify_face(self, frame, bbox):
        """
        Classify a detected face as "With Mask" or "Without Mask".
        
        Args:
            frame (numpy.ndarray): Input BGR image
            bbox (tuple): Face bounding box (x, y, w, h)
        
        Returns:
            tuple: (label, confidence) or (None, None) if invalid
        """
        # ── Extract and preprocess face ROI ──
        face_roi = FaceDetector.extract_face_roi(frame, bbox, target_size=(IMG_SIZE, IMG_SIZE))
        
        if face_roi is None:
            return None, None
        
        # ── Predict with the model ──
        prediction = self.model.predict(face_roi, verbose=0)[0]
        
        # ── Get label and confidence ──
        class_idx = np.argmax(prediction)
        confidence = prediction[class_idx]
        label = LABELS[class_idx]
        
        return label, confidence
    
    def process_frame(self, frame, save_no_mask=True):
        """
        Process a single frame: detect faces and classify masks.
        
        Args:
            frame (numpy.ndarray): Input BGR image
            save_no_mask (bool): Whether to save frames with no-mask detections
        
        Returns:
            numpy.ndarray: Annotated frame with bounding boxes and labels
        """
        # ── Detect faces ──
        faces = self.face_detector.detect_faces(frame)
        
        frame_has_no_mask = False
        
        for bbox in faces:
            # ── Classify each detected face ──
            label, confidence = self.classify_face(frame, bbox)
            
            if label is None:
                continue
            
            # ── Update statistics ──
            self.total_detections += 1
            if label == "With Mask":
                self.mask_detections += 1
            else:
                self.no_mask_detections += 1
                frame_has_no_mask = True
            
            # ── Get color based on classification ──
            color = COLORS[label]
            
            # ── Draw bounding box and label ──
            FaceDetector.draw_detection(frame, bbox, label, confidence, color)
        
        # ── Add alert text if no mask detected ──
        if frame_has_no_mask:
            self._draw_alert(frame, "⚠ WEAR MASK!")
            
            # Save frame with no-mask detection
            if save_no_mask:
                self._save_no_mask_frame(frame)
        
        # ── Add statistics overlay ──
        self._draw_stats(frame)
        
        # ── Update FPS counter ──
        self._update_fps()
        
        return frame
    
    def _draw_alert(self, frame, text):
        """
        Draw a prominent alert banner on the frame.
        
        Args:
            frame (numpy.ndarray): Input BGR image
            text (str): Alert text to display
        """
        h, w = frame.shape[:2]
        
        # ── Draw semi-transparent red banner ──
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 80), (w, h), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # ── Draw alert text ──
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(text, font, 1.2, 3)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h - 25
        
        cv2.putText(frame, text, (text_x, text_y), font, 1.2, (255, 255, 255), 3)
    
    def _draw_stats(self, frame):
        """
        Draw compliance statistics overlay on the frame.
        
        Shows:
          - FPS counter
          - Mask compliance percentage
          - Total detections count
        """
        h, w = frame.shape[:2]
        
        # ── Calculate compliance percentage ──
        if self.total_detections > 0:
            compliance = (self.mask_detections / self.total_detections) * 100
        else:
            compliance = 100.0
        
        # ── Draw stats background ──
        overlay = frame.copy()
        cv2.rectangle(overlay, (w - 280, 0), (w, 110), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # ── Draw stats text ──
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # FPS
        cv2.putText(frame, f"FPS: {self.fps:.0f}", 
                    (w - 270, 25), font, 0.6, (0, 255, 255), 2)
        
        # Compliance percentage (color changes based on value)
        comp_color = (0, 200, 0) if compliance >= 80 else (0, 165, 255) if compliance >= 50 else (0, 0, 255)
        cv2.putText(frame, f"Compliance: {compliance:.1f}%", 
                    (w - 270, 55), font, 0.6, comp_color, 2)
        
        # Detection counts
        cv2.putText(frame, f"Mask: {self.mask_detections} | No Mask: {self.no_mask_detections}", 
                    (w - 270, 85), font, 0.5, (200, 200, 200), 1)
        
        # Total
        cv2.putText(frame, f"Total: {self.total_detections}", 
                    (w - 270, 105), font, 0.5, (200, 200, 200), 1)
    
    def _update_fps(self):
        """Update FPS counter (calculated over 1-second intervals)."""
        self.fps_counter += 1
        elapsed = time.time() - self.fps_start_time
        
        if elapsed >= 1.0:
            self.fps = self.fps_counter / elapsed
            self.fps_counter = 0
            self.fps_start_time = time.time()
    
    def _save_no_mask_frame(self, frame):
        """
        Save a frame where no-mask was detected.
        Saves at most 1 frame per second to avoid flooding.
        
        Args:
            frame (numpy.ndarray): Annotated frame to save
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(SAVE_DIR, f"no_mask_{timestamp}.jpg")
        
        # Avoid saving too frequently (max 1 per second)
        if not hasattr(self, '_last_save_time'):
            self._last_save_time = 0
        
        current_time = time.time()
        if current_time - self._last_save_time >= 1.0:
            cv2.imwrite(filename, frame)
            self._last_save_time = current_time
    
    def run_webcam(self, camera_index=0):
        """
        Run real-time mask detection on webcam feed.
        
        Args:
            camera_index (int): Camera device index (default: 0)
        """
        print("📷 Starting webcam detection...")
        print("   Press 'q' or ESC to quit")
        print("   Press 's' to save current frame\n")
        
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("❌ Error: Could not open webcam!")
            return
        
        # ── Set camera resolution ──
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: Failed to read frame!")
                break
            
            # ── Process the frame ──
            annotated_frame = self.process_frame(frame)
            
            # ── Display the frame ──
            cv2.imshow("Face Mask Detection - Press 'q' to Quit", annotated_frame)
            
            # ── Handle keyboard input ──
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC
                break
            elif key == ord('s'):  # Save frame
                save_path = f"saved_frame_{datetime.now().strftime('%H%M%S')}.jpg"
                cv2.imwrite(save_path, annotated_frame)
                print(f"  💾 Frame saved → {save_path}")
        
        # ── Cleanup ──
        cap.release()
        cv2.destroyAllWindows()
        self._print_summary()
    
    def run_video(self, video_path):
        """
        Run mask detection on a video file.
        
        Args:
            video_path (str): Path to the input video file
        """
        if not os.path.exists(video_path):
            print(f"❌ Error: Video file not found: {video_path}")
            return
        
        print(f"🎥 Processing video: {video_path}")
        print("   Press 'q' or ESC to quit\n")
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print("❌ Error: Could not open video file!")
            return
        
        # ── Get video properties for output ──
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # ── Setup output video writer ──
        output_path = f"output_{os.path.basename(video_path)}"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"  📐 Resolution: {width}x{height}")
        print(f"  🎞️  FPS: {fps}  |  Total Frames: {total_frames}\n")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # ── Process every frame (or skip for performance) ──
            annotated_frame = self.process_frame(frame)
            
            # ── Write to output video ──
            out.write(annotated_frame)
            
            # ── Display the frame ──
            cv2.imshow("Face Mask Detection (Video) - Press 'q' to Quit", annotated_frame)
            
            # ── Show progress ──
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"  ⏳ Progress: {progress:.1f}% ({frame_count}/{total_frames})", end="\r")
            
            # ── Handle keyboard input ──
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
        
        # ── Cleanup ──
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        print(f"\n\n  💾 Output video saved → {output_path}")
        self._print_summary()
    
    def _print_summary(self):
        """Print detection session summary."""
        print("\n" + "=" * 60)
        print("📊 Detection Session Summary")
        print("=" * 60)
        print(f"  Total detections:    {self.total_detections}")
        print(f"  With mask:           {self.mask_detections}")
        print(f"  Without mask:        {self.no_mask_detections}")
        
        if self.total_detections > 0:
            compliance = (self.mask_detections / self.total_detections) * 100
            print(f"  Compliance rate:     {compliance:.1f}%")
        
        print(f"  No-mask frames:      {SAVE_DIR}/")
        print("=" * 60 + "\n")


def main():
    """
    Main entry point for real-time face mask detection.
    Supports webcam, video file, and image file inputs.
    """
    parser = argparse.ArgumentParser(
        description="Real-Time Face Mask Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python detect.py                             # Webcam
  python detect.py --source video.mp4          # Video file
  python detect.py --model custom_model.h5     # Custom model
  python detect.py --face-method dnn           # Use DNN face detector
        """
    )
    parser.add_argument(
        "-s", "--source",
        type=str,
        default="0",
        help="Input source: '0' for webcam, or path to video file (default: 0)"
    )
    parser.add_argument(
        "-m", "--model",
        type=str,
        default=MODEL_PATH,
        help=f"Path to the trained model (default: {MODEL_PATH})"
    )
    parser.add_argument(
        "-f", "--face-method",
        type=str,
        default="haar",
        choices=["haar", "dnn"],
        help="Face detection method: 'haar' or 'dnn' (default: haar)"
    )
    
    args = parser.parse_args()
    
    # ── Initialize the mask detector ──
    detector = MaskDetector(
        model_path=args.model,
        face_method=args.face_method
    )
    
    # ── Run detection ──
    if args.source == "0" or args.source.isdigit():
        # Webcam input
        detector.run_webcam(camera_index=int(args.source))
    else:
        # Video file input
        detector.run_video(args.source)


if __name__ == "__main__":
    main()

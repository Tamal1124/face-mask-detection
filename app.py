"""
============================================================
🖥️  Face Mask Detection - Streamlit GUI Application
============================================================
A beautiful, interactive web GUI for the Face Mask Detection
system built with Streamlit.

Features:
  - Live webcam feed with real-time detection
  - Video file upload and processing
  - Image upload for single-frame detection
  - Compliance statistics dashboard
  - Alert system for no-mask detections
  - Responsive, modern UI

Usage:
  streamlit run app.py
============================================================
"""

import os
import sys
import cv2
import time
import tempfile
import numpy as np
import streamlit as st
from datetime import datetime
from PIL import Image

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


# ──────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Face Mask Detection System",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ──────────────────────────────────────────────
# Custom CSS for Premium Look
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Main Theme ── */
    .main {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0d0d2b 100%);
    }
    
    /* ── Title Styling ── */
    .title-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .title-container h1 {
        color: white;
        font-size: 2.5rem;
        margin: 0;
        font-weight: 700;
    }
    .title-container p {
        color: rgba(255, 255, 255, 0.85);
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    
    /* ── Metric Cards ── */
    .metric-card {
        background: linear-gradient(135deg, #1e1e3f 0%, #2d2d5e 100%);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    .metric-label {
        color: rgba(255, 255, 255, 0.7);
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .green { color: #00e676; }
    .red { color: #ff5252; }
    .blue { color: #448aff; }
    .yellow { color: #ffd740; }
    
    /* ── Alert Banner ── */
    .alert-banner {
        background: linear-gradient(135deg, #ff1744 0%, #d50000 100%);
        color: white;
        padding: 1rem 2rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.3rem;
        font-weight: 700;
        animation: pulse 1.5s infinite;
        margin: 1rem 0;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }
    
    /* ── Success Banner ── */
    .success-banner {
        background: linear-gradient(135deg, #00e676 0%, #00c853 100%);
        color: white;
        padding: 1rem 2rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.3rem;
        font-weight: 700;
        margin: 1rem 0;
    }
    
    /* ── Sidebar ── */
    .css-1d391kg {
        background: #1a1a3e;
    }
    
    /* ── Status indicator ── */
    .status-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 8px;
    }
    .status-online { background: #00e676; }
    .status-offline { background: #ff5252; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Cached Model Loading
# ──────────────────────────────────────────────
@st.cache_resource
def load_mask_model(model_path):
    """Load and cache the mask detection model."""
    if not os.path.exists(model_path):
        return None
    return load_model(model_path)


@st.cache_resource
def get_face_detector():
    """Initialize and cache the face detector."""
    return FaceDetector(method="haar")


def classify_face(model, frame, bbox):
    """
    Classify a detected face as masked or unmasked.
    
    Args:
        model: Loaded Keras model
        frame: Input BGR image
        bbox: Face bounding box (x, y, w, h)
    
    Returns:
        tuple: (label, confidence)
    """
    face_roi = FaceDetector.extract_face_roi(frame, bbox, target_size=(IMG_SIZE, IMG_SIZE))
    
    if face_roi is None:
        return None, None
    
    prediction = model.predict(face_roi, verbose=0)[0]
    class_idx = np.argmax(prediction)
    confidence = prediction[class_idx]
    label = LABELS[class_idx]
    
    return label, confidence


def process_frame(model, face_detector, frame):
    """
    Process a single frame for mask detection.
    
    Returns:
        tuple: (annotated_frame, results_dict)
    """
    faces = face_detector.detect_faces(frame)
    
    results = {
        "total": len(faces),
        "with_mask": 0,
        "without_mask": 0,
        "detections": []
    }
    
    for bbox in faces:
        label, confidence = classify_face(model, frame, bbox)
        
        if label is None:
            continue
        
        if label == "With Mask":
            results["with_mask"] += 1
            color = (0, 200, 0)  # Green
        else:
            results["without_mask"] += 1
            color = (0, 0, 255)  # Red
        
        results["detections"].append({
            "label": label,
            "confidence": confidence,
            "bbox": bbox
        })
        
        # Draw bounding box
        FaceDetector.draw_detection(frame, bbox, label, confidence, color)
    
    return frame, results


# ──────────────────────────────────────────────
# Main Application
# ──────────────────────────────────────────────
def main():
    """Main Streamlit application."""
    
    # ── Title ──
    st.markdown("""
    <div class="title-container">
        <h1>🎭 Face Mask Detection System</h1>
        <p>AI-Powered Real-Time Face Mask Compliance Monitoring</p>
    </div>
    """, unsafe_allow_html=True)
    
    # ── Sidebar ──
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        st.markdown("---")
        
        # Model path
        model_path = st.text_input(
            "Model Path",
            value=MODEL_PATH,
            help="Path to the trained .h5 model file"
        )
        
        # Detection mode
        mode = st.selectbox(
            "Detection Mode",
            ["📷 Image Upload", "🎥 Video Upload", "📹 Live Webcam"],
            index=0
        )
        
        # Confidence threshold
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.5,
            max_value=1.0,
            value=0.7,
            step=0.05,
            help="Minimum confidence to display detection"
        )
        
        st.markdown("---")
        st.markdown("### 📖 How to Use")
        st.markdown("""
        1. Train your model with `train.py`
        2. Select a detection mode
        3. Upload an image/video or start webcam
        4. View real-time results!
        """)
        
        st.markdown("---")
        st.markdown("### 🎨 Legend")
        st.markdown("🟢 **Green Box** → Wearing Mask")
        st.markdown("🔴 **Red Box** → No Mask Detected")
    
    # ── Load Model ──
    model = load_mask_model(model_path)
    face_detector = get_face_detector()
    
    if model is None:
        st.error(f"❌ Model not found at `{model_path}`. Please train the model first!")
        st.code("python train.py --dataset dataset/", language="bash")
        st.info("After training, restart this app to load the model.")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # ──────────────────────────────────────
    # Mode: Image Upload
    # ──────────────────────────────────────
    if mode == "📷 Image Upload":
        st.markdown("### 📷 Upload an Image for Detection")
        
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Upload a face image to detect mask status"
        )
        
        if uploaded_file is not None:
            # Read the image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            # Process the frame
            annotated_frame, results = process_frame(model, face_detector, frame)
            
            # Display results in columns
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Convert BGR to RGB for display
                display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                st.image(display_frame, caption="Detection Result", use_container_width=True)
            
            with col2:
                # Statistics cards
                st.markdown("### 📊 Results")
                
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Faces Detected</div>
                    <div class="metric-value blue">{results['total']}</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("")  # Spacing
                
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">With Mask</div>
                    <div class="metric-value green">{results['with_mask']}</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("")
                
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Without Mask</div>
                    <div class="metric-value red">{results['without_mask']}</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Alert banner
                if results["without_mask"] > 0:
                    st.markdown("""
                    <div class="alert-banner">
                        ⚠️ WEAR MASK! Non-compliant faces detected!
                    </div>
                    """, unsafe_allow_html=True)
                elif results["total"] > 0:
                    st.markdown("""
                    <div class="success-banner">
                        ✅ All faces are wearing masks!
                    </div>
                    """, unsafe_allow_html=True)
                
                # Compliance percentage
                if results["total"] > 0:
                    compliance = (results["with_mask"] / results["total"]) * 100
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Compliance Rate</div>
                        <div class="metric-value {'green' if compliance >= 80 else 'yellow' if compliance >= 50 else 'red'}">{compliance:.0f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Detailed detection list
                if results["detections"]:
                    st.markdown("### 🔍 Details")
                    for i, det in enumerate(results["detections"], 1):
                        emoji = "✅" if det["label"] == "With Mask" else "❌"
                        st.markdown(f"{emoji} Face {i}: **{det['label']}** ({det['confidence']:.1%})")
    
    # ──────────────────────────────────────
    # Mode: Video Upload
    # ──────────────────────────────────────
    elif mode == "🎥 Video Upload":
        st.markdown("### 🎥 Upload a Video for Detection")
        
        uploaded_video = st.file_uploader(
            "Choose a video file...",
            type=["mp4", "avi", "mov", "mkv"],
            help="Upload a video file for mask detection"
        )
        
        if uploaded_video is not None:
            # Save to temporary file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_video.read())
            tfile.close()
            
            cap = cv2.VideoCapture(tfile.name)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Stats tracking
            total_mask = 0
            total_no_mask = 0
            total_faces = 0
            
            # Display area
            col1, col2 = st.columns([2, 1])
            
            with col1:
                stframe = st.empty()
                progress_bar = st.progress(0)
            
            with col2:
                stats_placeholder = st.empty()
                alert_placeholder = st.empty()
            
            stop_button = st.button("⏹ Stop Processing")
            
            frame_count = 0
            
            while cap.isOpened() and not stop_button:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Process every 2nd frame for speed
                if frame_count % 2 == 0:
                    annotated_frame, results = process_frame(model, face_detector, frame)
                    
                    total_faces += results["total"]
                    total_mask += results["with_mask"]
                    total_no_mask += results["without_mask"]
                    
                    # Display frame
                    display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    stframe.image(display_frame, channels="RGB", use_container_width=True)
                    
                    # Update stats
                    compliance = (total_mask / max(1, total_faces)) * 100
                    
                    stats_placeholder.markdown(f"""
                    ### 📊 Live Stats
                    - 👤 **Faces Detected:** {total_faces}
                    - ✅ **With Mask:** {total_mask}
                    - ❌ **Without Mask:** {total_no_mask}
                    - 📈 **Compliance:** {compliance:.1f}%
                    """)
                    
                    if results["without_mask"] > 0:
                        alert_placeholder.markdown("""
                        <div class="alert-banner">⚠️ WEAR MASK!</div>
                        """, unsafe_allow_html=True)
                    else:
                        alert_placeholder.empty()
                
                # Update progress
                progress = frame_count / total_frames
                progress_bar.progress(progress)
            
            cap.release()
            os.unlink(tfile.name)
            
            st.success("✅ Video processing complete!")
            
            # Final summary
            if total_faces > 0:
                final_compliance = (total_mask / total_faces) * 100
                st.markdown(f"""
                ### 📋 Final Report
                | Metric | Value |
                |--------|-------|
                | Total Faces Detected | {total_faces} |
                | With Mask | {total_mask} |
                | Without Mask | {total_no_mask} |
                | **Compliance Rate** | **{final_compliance:.1f}%** |
                """)
    
    # ──────────────────────────────────────
    # Mode: Live Webcam
    # ──────────────────────────────────────
    elif mode == "📹 Live Webcam":
        st.markdown("### 📹 Live Webcam Detection")
        st.info("🔧 Note: Live webcam in Streamlit uses periodic frame capture. For best real-time performance, use `detect.py` directly.")
        
        col1, col2 = st.columns([2, 1])
        
        run = st.checkbox("▶️ Start Webcam", value=False)
        
        if run:
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                st.error("❌ Could not open webcam!")
                return
            
            with col1:
                frame_placeholder = st.empty()
            
            with col2:
                stats_placeholder = st.empty()
                alert_placeholder = st.empty()
            
            total_mask = 0
            total_no_mask = 0
            total_faces = 0
            
            while run:
                ret, frame = cap.read()
                if not ret:
                    st.error("❌ Failed to capture frame!")
                    break
                
                annotated_frame, results = process_frame(model, face_detector, frame)
                
                total_faces += results["total"]
                total_mask += results["with_mask"]
                total_no_mask += results["without_mask"]
                
                # Display frame
                display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(display_frame, channels="RGB", use_container_width=True)
                
                # Update stats
                compliance = (total_mask / max(1, total_faces)) * 100
                stats_placeholder.markdown(f"""
                ### 📊 Live Stats
                - 👤 **Faces:** {results['total']}
                - ✅ **Mask:** {total_mask}
                - ❌ **No Mask:** {total_no_mask}
                - 📈 **Compliance:** {compliance:.1f}%
                """)
                
                if results["without_mask"] > 0:
                    alert_placeholder.markdown("""
                    <div class="alert-banner">⚠️ WEAR MASK!</div>
                    """, unsafe_allow_html=True)
                else:
                    alert_placeholder.empty()
                
                # Small delay for Streamlit
                time.sleep(0.1)
            
            cap.release()


if __name__ == "__main__":
    main()

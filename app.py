import streamlit as st
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
import cv2
import numpy as np
from datetime import datetime
import av
import time
import queue
import threading

# Page configuration
st.set_page_config(
    page_title="Smart Garbage Classifier",
    page_icon="Recycling",
    layout="wide"
)

# Define trash bins with colors and carbon savings (kg CO2 per item)
TRASH_BINS = {
    "cardboard": {
        "bin_name": "Blue Bin",
        "display_name": "Cardboard",
        "bg_color": "#3498db",
        "text_color": "#ffffff",
        "carbon_saved": 0.15
    },
    "glass": {
        "bin_name": "Green Bin",
        "display_name": "Glass",
        "bg_color": "#2ecc71",
        "text_color": "#ffffff",
        "carbon_saved": 0.3
    },
    "metal": {
        "bin_name": "Yellow Bin",
        "display_name": "Metal",
        "bg_color": "#f1c40f",
        "text_color": "#000000",
        "carbon_saved": 0.5
    },
    "paper": {
        "bin_name": "Blue Bin",
        "display_name": "Paper",
        "bg_color": "#3498db",
        "text_color": "#ffffff",
        "carbon_saved": 0.2
    },
    "plastic": {
        "bin_name": "Yellow Bin",
        "display_name": "Plastic",
        "bg_color": "#f39c12",
        "text_color": "#ffffff",
        "carbon_saved": 0.25
    },
    "trash": {
        "bin_name": "Black Bin",
        "display_name": "General Waste",
        "bg_color": "#34495e",
        "text_color": "#ffffff",
        "carbon_saved": 0.0
    },
}

# Load model
@st.cache_resource
def load_model():
    processor = AutoImageProcessor.from_pretrained("yangy50/garbage-classification")
    model = AutoModelForImageClassification.from_pretrained("yangy50/garbage-classification")
    model.eval()
    return processor, model

processor, model = load_model()

# Shared state for real-time display (thread-safe)
class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.prediction = None
        self.confidence = 0.0
        self.bin_info = None
        self.frame_queue = queue.Queue(maxsize=2)  # Small queue for frames to process
        self.processing_active = False
    
    def update(self, prediction, confidence, bin_info):
        with self.lock:
            self.prediction = prediction
            self.confidence = confidence
            self.bin_info = bin_info
    
    def get(self):
        with self.lock:
            return self.prediction, self.confidence, self.bin_info
    
    def put_frame(self, frame):
        if self.frame_queue.qsize() < 2:
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass
    
    def start_processing(self):
        with self.lock:
            if not self.processing_active:
                self.processing_active = True
                return True
            return False
    
    def stop_processing(self):
        with self.lock:
            self.processing_active = False

# Initialize ALL session state variables FIRST
if 'detection_history' not in st.session_state:
    st.session_state.detection_history = []

if 'total_carbon_saved' not in st.session_state:
    st.session_state.total_carbon_saved = 0.0

if 'detection_queue' not in st.session_state:
    st.session_state.detection_queue = queue.Queue()

if 'shared_state' not in st.session_state:
    st.session_state.shared_state = SharedState()

# Background processing thread
class BackgroundProcessor(threading.Thread):
    def __init__(self, shared_state, detection_queue):
        super().__init__(daemon=True)
        self.shared_state = shared_state
        self.detection_queue = detection_queue
        self.last_saved_prediction = None
        self.last_save_time = 0
        self.running = True
        
    def run(self):
        while self.running:
            try:
                # Get frame from queue (with timeout)
                frame = self.shared_state.frame_queue.get(timeout=1)
                
                # Process the frame
                small_img = cv2.resize(frame, (224, 224))
                rgb_img = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_img)
                
                # Predict
                inputs = processor(images=pil_img, return_tensors="pt")
                with torch.no_grad():
                    outputs = model(**inputs)
                    logits = outputs.logits
                
                predicted_class_idx = logits.argmax(-1).item()
                predicted_prob = torch.softmax(logits, dim=-1)[0][predicted_class_idx].item()
                
                # Update prediction
                prediction = model.config.id2label[predicted_class_idx]
                
                # Get bin info
                bin_info = TRASH_BINS.get(
                    prediction.lower(), 
                    {
                        "bin_name": "Unknown Bin",
                        "display_name": "Unknown",
                        "bg_color": "#95a5a6",
                        "text_color": "#ffffff",
                        "carbon_saved": 0.0
                    }
                )
                
                # Update shared state
                self.shared_state.update(prediction, predicted_prob, bin_info)
                
                # Auto-save detection if confidence is high
                current_time = time.time()
                if (predicted_prob > 0.7 and 
                    prediction != self.last_saved_prediction and
                    current_time - self.last_save_time > 5):
                    
                    self.last_saved_prediction = prediction
                    self.last_save_time = current_time
                    
                    # Add to queue
                    detection = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "type": bin_info['display_name'],
                        "confidence": predicted_prob,
                        "bin": bin_info['bin_name'],
                        "carbon_saved": bin_info['carbon_saved']
                    }
                    self.detection_queue.put(detection)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Background processing error: {e}")
    
    def stop(self):
        self.running = False

# Start background processor
if 'bg_processor' not in st.session_state:
    st.session_state.bg_processor = BackgroundProcessor(
        st.session_state.shared_state,
        st.session_state.detection_queue
    )
    st.session_state.bg_processor.start()

# Video processor class - ONLY handles video display, NO AI processing
class GarbageClassifier:
    def __init__(self):
        self.frame_count = 0
        
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Get shared state
        shared_state = st.session_state.shared_state
        
        # Send frame to background processor (every 60 frames)
        self.frame_count += 1
        if self.frame_count % 60 == 0:
            shared_state.put_frame(img.copy())
        
        # Get current detection (no processing here)
        prediction, confidence, bin_info = shared_state.get()
        
        # Draw SIMPLE overlay
        if confidence > 0.5 and bin_info:
            # Simple solid background
            cv2.rectangle(img, (10, 10), (400, 90), (0, 0, 0), -1)
            cv2.rectangle(img, (10, 10), (400, 90), (0, 255, 0), 2)
            
            # Text
            cv2.putText(img, bin_info['display_name'], (20, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(img, f"{confidence*100:.0f}%", (20, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(img, bin_info['bin_name'], (20, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# Process detection queue
def process_detection_queue():
    while not st.session_state.detection_queue.empty():
        try:
            detection = st.session_state.detection_queue.get_nowait()
            st.session_state.detection_history.append(detection)
            st.session_state.total_carbon_saved += detection['carbon_saved']
        except queue.Empty:
            break

# Main UI
st.title("Smart Garbage Classification System (Real-time)")
st.write("Turn on your camera and point it at trash to identify type and correct bin")

# Process any queued detections
process_detection_queue()

# Columns
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Camera Feed")
    
    # WebRTC Configuration
    RTC_CONFIGURATION = RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )
    
    # Webcam streamer - MINIMAL settings
    ctx = webrtc_streamer(
        key="garbage-classifier",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=GarbageClassifier,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 15}
            },
            "audio": False
        },
        async_processing=True,
    )

with col2:
    st.subheader("Current Bin to Use")
    
    # Get current detection from shared state
    prediction, confidence, bin_info = st.session_state.shared_state.get()
    
    if prediction and confidence > 0.5 and bin_info:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, {bin_info['bg_color']} 0%, {bin_info['bg_color']}dd 100%);
            color: {bin_info['text_color']};
            padding: 40px;
            margin: 10px 0;
            border-radius: 15px;
            box-shadow: 0 8px 16px rgba(0,0,0,0.2);
            border-left: 8px solid {bin_info['bg_color']};
            text-align: center;
        ">
            <h1 style="margin: 0; color: {bin_info['text_color']}; font-size: 48px;">
                {bin_info['bin_name']}
            </h1>
            <p style="margin: 15px 0 0 0; font-weight: bold; color: {bin_info['text_color']}; font-size: 24px;">
                {bin_info['display_name']}
            </p>
            <p style="margin: 10px 0 0 0; color: {bin_info['text_color']}; font-size: 18px;">
                Confidence: {confidence*100:.1f}%
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Carbon savings info
        if bin_info['carbon_saved'] > 0:
            st.success(f"Carbon Saved: {bin_info['carbon_saved']:.2f} kg CO2")
        else:
            st.info("No carbon saved (general waste)")
            
        # Manual save button
        if confidence > 0.7:
            if st.button("💾 Save Detection", key="manual_save"):
                detection = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "type": bin_info['display_name'],
                    "confidence": confidence,
                    "bin": bin_info['bin_name'],
                    "carbon_saved": bin_info['carbon_saved']
                }
                st.session_state.detection_history.append(detection)
                st.session_state.total_carbon_saved += bin_info['carbon_saved']
                st.success("✅ Saved!")
                time.sleep(0.5)
                st.rerun()
    else:
        st.info("📷 Point camera at trash to detect")

# Recycling Bin Guide - Below camera
st.markdown("---")
st.subheader("Recycling Bin Guide")

guide_cols = st.columns(3)
bin_list = list(TRASH_BINS.items())

for idx, (trash_type, info) in enumerate(bin_list):
    col_idx = idx % 3
    with guide_cols[col_idx]:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, {info['bg_color']} 0%, {info['bg_color']}dd 100%);
            color: {info['text_color']};
            padding: 20px;
            margin: 10px 0;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            text-align: center;
        ">
            <h4 style="margin: 0; color: {info['text_color']};">
                {info['bin_name']}
            </h4>
            <p style="margin: 5px 0; font-weight: bold; color: {info['text_color']};">
                {info['display_name']}
            </p>
            <p style="margin: 5px 0; font-size: 12px; color: {info['text_color']};">
                {info['carbon_saved']:.2f} kg CO2/item
            </p>
        </div>
        """, unsafe_allow_html=True)

# Detection History and Carbon Tracking
st.markdown("---")
col_stats1, col_stats2 = st.columns(2)

with col_stats1:
    st.subheader("Detection History")
    
    if len(st.session_state.detection_history) > 0:
        # Show last 10 detections
        recent_history = st.session_state.detection_history[-10:][::-1]
        
        for detection in recent_history:
            st.markdown(f"""
            <div style="
                background-color: #f0f0f0;
                padding: 10px;
                margin: 5px 0;
                border-radius: 5px;
                border-left: 4px solid #3498db;
            ">
                <strong>{detection['type']}</strong> - {detection['bin']}<br>
                <small>{detection['timestamp']} | {detection['confidence']*100:.0f}% | +{detection['carbon_saved']:.2f} kg CO2</small>
            </div>
            """, unsafe_allow_html=True)
        
        # Clear history button
        if st.button("🗑️ Clear History"):
            st.session_state.detection_history = []
            st.session_state.total_carbon_saved = 0.0
            st.rerun()
    else:
        st.info("No detections yet. Start scanning trash!")

with col_stats2:
    st.subheader("Carbon Impact")
    
    # Total items detected
    total_items = len(st.session_state.detection_history)
    st.metric("Total Items Recycled", total_items)
    
    # Total carbon saved
    st.metric("Total Carbon Saved", f"{st.session_state.total_carbon_saved:.2f} kg CO2")
    
    # Equivalent to
    if st.session_state.total_carbon_saved > 0:
        trees_equivalent = st.session_state.total_carbon_saved / 21
        km_driven = st.session_state.total_carbon_saved / 0.12
        
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #27ae60 0%, #229954 100%);
            color: white;
            padding: 20px;
            margin: 10px 0;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        ">
            <h4 style="margin: 0; color: white;">Equivalent Impact</h4>
            <p style="margin: 10px 0 0 0;">
                <strong>{trees_equivalent:.3f}</strong> trees planted<br>
                <strong>{km_driven:.1f}</strong> km of driving saved
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Breakdown by type
    if total_items > 0:
        st.markdown("**Breakdown by Type:**")
        type_counts = {}
        for detection in st.session_state.detection_history:
            type_name = detection['type']
            if type_name in type_counts:
                type_counts[type_name] += 1
            else:
                type_counts[type_name] = 1
        
        for type_name, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
            st.write(f"- {type_name}: {count}")

# Sidebar
with st.sidebar:
    st.header("How to Use")
    st.write("""
    1. Click **START** to turn on camera
    2. Allow camera access
    3. Point camera at trash item
    4. System processes in background
    5. Auto-saves at 70%+ confidence
    
    **Tips:**
    - Move trash closer to camera
    - Ensure good lighting
    - Hold trash steady
    - Processing happens every ~4 seconds
    """)
    
    st.header("Carbon Savings")
    st.write("""
    **Average CO2 saved per item:**
    - Metal: 0.5 kg
    - Glass: 0.3 kg
    - Plastic: 0.25 kg
    - Paper: 0.2 kg
    - Cardboard: 0.15 kg
    """)
    
    st.header("Technical Info")
    st.write(f"""
    - Resolution: 640x480 @ 15fps
    - Background AI processing
    - Frame sampling: Every 60 frames
    - Auto-save: 70%+ confidence
    - Detections: {len(st.session_state.detection_history)}
    """)

# Custom CSS
st.markdown("""
<style>
    .stProgress > div > div > div > div {
        background-color: #00ff00;
    }
</style>
""", unsafe_allow_html=True)
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from engine import AyurEngine

st.set_page_config(page_title="Ayur-Vriksha Drone Portal", layout="wide")
st.title("🌿 Ayur-Vriksha: Autonomous Potency Analyzer")

# Load the AI Engine
@st.cache_resource
def load_engine():
    return AyurEngine(model_path='runs/detect/AyurVriksha_Final/weights/best.pt')

engine = load_engine()

# Sidebar
st.sidebar.header("Drone Telemetry Simulation")
altitude = st.sidebar.slider("Simulated Altitude (m)", 5, 50, 10)

uploaded_file = st.file_uploader("Upload Drone Field Scan", type=['jpg', 'png', 'jpeg'])

if uploaded_file:
    # Convert uploaded image to OpenCV format
    image = Image.open(uploaded_file)
    frame = np.array(image)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    
    st.write("---")
    col1, col2 = st.columns(2)
    
    with st.spinner('Analyzing Spectral Signature...'):
        results, heatmap = engine.process_frame(frame)
        
        with col1:
            st.subheader("AI Species Identification")
            # Draw the real boxes found by your trained model
            annotated_frame = results[0].plot()
            
            # Check what the AI found
            if len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    # Get the class ID and name from the model
                    class_id = int(box.cls[0])
                    label = results[0].names[class_id]
                    if label == "Ashoka" and conf < 0.85:
                      continue
                    conf = float(box.conf[0])
                    st.success(f"Detected: {label} ({conf*100:.1f}% Confidence)")
            else:
                st.warning("Scanning... No medicinal herbs identified in this frame.")
                
            st.image(annotated_frame, channels="BGR", use_container_width=True)

        with col2:
            st.subheader("Medicinal Potency Heatmap")
            st.image(heatmap, channels="BGR", use_container_width=True)
            
    st.success(f"Analysis Complete for altitude: {altitude}m")
from ultralytics import YOLO
import os

# 1. Load the pre-trained 'Nano' model (fast, accurate, and professional)
model = YOLO('yolov8n.pt')

# 2. Path to your data configuration
# Ensure this path matches where you moved the files!
DATA_YAML = './datasets/herb_data/data.yaml'

def start_training():
    print("🚀 Ayur-Vriksha Drone: Initiating Neural Network Training...")
    
    # 3. Start the training process
    # We use 50 epochs for high quality; it will save the best version automatically.
    results = model.train(
        data=DATA_YAML,
        epochs=50,         # High-quality training depth
        imgsz=640,        # Standard drone-view resolution
        plots=True,       # Generates performance charts for your report
        name='AyurVriksha_Final'
    )
    
    print("✅ Training Complete!")
    print("Your 'Smart Brain' is saved at: runs/detect/AyurVriksha_Final/weights/best.pt")

if __name__ == '__main__':
    start_training()
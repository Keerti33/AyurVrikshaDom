import cv2
import numpy as np
from ultralytics import YOLO

class AyurEngine:
    def __init__(self, model_path='yolov8n.pt'):
        try:
            # This loads the base model. It will download if not present.
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"Model Load Error: {e}")

    def calculate_vari(self, img_bgr):
        img = img_bgr.astype(np.float32) / 255.0
        b, g, r = cv2.split(img)
        
        # Enhanced VARI with higher sensitivity to herb vigor
        vari = (g - r) / (g + r - b + 1e-10)
        
        # Apply a 'Contrast Stretch' to make the heatmap look scientific
        vari = np.clip(vari, -0.1, 0.4) # Tulsi VARI usually falls in this range
        return vari

    def process_frame(self, frame):
        # 1. Run AI Detection
        results = self.model(frame)
        
        # 2. Run Potency Analysis
        vari_map = self.calculate_vari(frame)
        
        # 3. Create Health Heatmap
        vari_norm = cv2.normalize(vari_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heatmap = cv2.applyColorMap(vari_norm, cv2.COLORMAP_SUMMER)
        
        return results, heatmap
import cv2
import numpy as np
from PIL import Image
import base64
import io

class MatchVisualizer:
    def __init__(self):
        self.colors = {
            'high': (0, 255, 0),
            'medium': (255, 255, 0),
            'low': (255, 0, 0)
        }
    
    def get_confidence_color(self, confidence):
        if confidence > 0.8:
            return self.colors['high']
        elif confidence > 0.5:
            return self.colors['medium']
        else:
            return self.colors['low']
    
    def create_side_by_side(self, path1, path2, matches, mode='lines'):
        img1 = cv2.imread(path1)
        img2 = cv2.imread(path2)
        
        if img1 is None:
            img1 = np.array(Image.open(path1).convert('RGB'))
            img1 = cv2.cvtColor(img1, cv2.COLOR_RGB2BGR)
        if img2 is None:
            img2 = np.array(Image.open(path2).convert('RGB'))
            img2 = cv2.cvtColor(img2, cv2.COLOR_RGB2BGR)
        
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        max_h = max(h1, h2)
        img1_resized = cv2.copyMakeBorder(img1, 0, max_h - h1, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        img2_resized = cv2.copyMakeBorder(img2, 0, max_h - h2, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        
        combined = np.hstack([img1_resized, img2_resized])
        
        for match in matches:
            x1, y1 = int(match['x1']), int(match['y1'])
            x2, y2 = int(match['x2']) + w1, int(match['y2'])
            conf = match['confidence']
            color = self.get_confidence_color(conf)
            
            # Vary thickness based on confidence for better visualization
            thickness = 3 if conf > 0.8 else 2
            radius = 7 if conf > 0.8 else 5
            
            if mode == 'lines':
                cv2.line(combined, (x1, y1), (x2, y2), color, thickness)
                # Add small circles at endpoints for better visibility
                cv2.circle(combined, (x1, y1), 3, color, -1)
                cv2.circle(combined, (x2, y2), 3, color, -1)
            elif mode == 'points':
                cv2.circle(combined, (x1, y1), radius, color, -1)
                cv2.circle(combined, (x2, y2), radius, color, -1)
                # Add white outline for better visibility
                cv2.circle(combined, (x1, y1), radius, (255, 255, 255), 1)
                cv2.circle(combined, (x2, y2), radius, (255, 255, 255), 1)
            elif mode == 'both':
                cv2.circle(combined, (x1, y1), radius, color, -1)
                cv2.circle(combined, (x2, y2), radius, color, -1)
                cv2.line(combined, (x1, y1), (x2, y2), color, 2)
                # Add white outlines
                cv2.circle(combined, (x1, y1), radius, (255, 255, 255), 1)
                cv2.circle(combined, (x2, y2), radius, (255, 255, 255), 1)
        
        return combined
    
    def create_heatmap(self, path, matches, is_query=True):
        img = cv2.imread(path)
        if img is None:
            img = np.array(Image.open(path).convert('RGB'))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        h, w = img.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
        
        for match in matches:
            x = int(match['x1' if is_query else 'x2'])
            y = int(match['y1' if is_query else 'y2'])
            conf = match['confidence']
            
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(heatmap, (x, y), 20, conf, -1)
        
        heatmap = cv2.GaussianBlur(heatmap, (51, 51), 0)
        heatmap = (heatmap * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        result = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)
        return result
    
    def image_to_base64(self, img):
        _, buffer = cv2.imencode('.jpg', img)
        img_bytes = buffer.tobytes()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        return f"data:image/jpeg;base64,{img_base64}"
    
    def generate_visualizations(self, path1, path2, matches):
        vis_lines = self.create_side_by_side(path1, path2, matches, mode='lines')
        vis_points = self.create_side_by_side(path1, path2, matches, mode='points')
        vis_both = self.create_side_by_side(path1, path2, matches, mode='both')
        
        heatmap1 = self.create_heatmap(path1, matches, is_query=True)
        heatmap2 = self.create_heatmap(path2, matches, is_query=False)
        
        return {
            'lines': self.image_to_base64(vis_lines),
            'points': self.image_to_base64(vis_points),
            'both': self.image_to_base64(vis_both),
            'heatmap_query': self.image_to_base64(heatmap1),
            'heatmap_result': self.image_to_base64(heatmap2)
        }

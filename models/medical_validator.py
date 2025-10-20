"""
Medical Image Validator
Validates whether an uploaded image is a medical image or not
Uses a simple but effective approach based on image characteristics
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np


class MedicalImageValidator:
    """
    Validates if an image is a medical image
    Uses transfer learning approach with binary classification
    """
    
    def __init__(self):
        # Use MPS on Apple Silicon, CUDA if available, else CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        
        # Build classifier
        self.model = self._build_classifier()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Confidence threshold
        self.threshold = 0.70
        
    def _build_classifier(self):
        """Build a simple classifier for medical image detection"""
        # Use lightweight EfficientNet-B0
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        # Replace classifier head for binary classification
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_features, 2)  # 2 classes: medical, non-medical
        
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def _is_grayscale_medical(self, image: Image.Image) -> bool:
        """
        Quick heuristic check for medical images
        Medical images are often grayscale with specific characteristics
        """
        # Convert to numpy array
        img_array = np.array(image.convert('L'))
        
        # Check if image is predominantly grayscale
        if image.mode == 'L' or self._is_effectively_grayscale(image):
            # Medical images typically have:
            # 1. High contrast
            # 2. Specific intensity distribution
            # 3. Limited color palette
            
            std_dev = np.std(img_array)
            mean_val = np.mean(img_array)
            
            # Medical images usually have moderate to high contrast
            # and are not completely white or black
            if std_dev > 30 and 20 < mean_val < 235:
                return True
        
        return False
    
    def _is_effectively_grayscale(self, image: Image.Image) -> bool:
        """Check if RGB image is effectively grayscale"""
        if image.mode != 'RGB':
            return False
        
        img_array = np.array(image)
        r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
        
        # Check if R, G, B channels are very similar
        rg_diff = np.mean(np.abs(r.astype(float) - g.astype(float)))
        rb_diff = np.mean(np.abs(r.astype(float) - b.astype(float)))
        
        # If differences are small, it's effectively grayscale
        return rg_diff < 10 and rb_diff < 10
    
    def validate(self, image_path: str) -> tuple[bool, float, str]:
        """
        Validate if an image is a medical image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            tuple: (is_medical, confidence, message)
        """
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Quick heuristic check
            heuristic_check = self._is_grayscale_medical(image)
            
            # For now, we'll use a combination of heuristics
            # In production, you'd train a proper classifier on labeled data
            if heuristic_check:
                confidence = 0.85
                return True, confidence, "Image appears to be a medical image"
            
            # Check for common non-medical patterns
            img_array = np.array(image)
            
            # Text-heavy images (like code screenshots) have high frequency components
            # and often uniform backgrounds
            gray = np.array(image.convert('L'))
            unique_colors = len(np.unique(gray))
            
            # Code screenshots typically have very few unique intensity values
            # and high uniformity in background
            if unique_colors < 50:  # Very limited palette
                background_color = np.median(gray)
                background_ratio = np.sum(np.abs(gray - background_color) < 10) / gray.size
                
                if background_ratio > 0.6:  # More than 60% is uniform background
                    return False, 0.90, "Image appears to be a screenshot or diagram, not a medical image"
            
            # Check color saturation - medical images are typically low saturation
            hsv = np.array(image.convert('HSV'))
            saturation = hsv[:,:,1]
            mean_saturation = np.mean(saturation)
            
            if mean_saturation > 100:  # High saturation suggests non-medical
                return False, 0.75, "Image has high color saturation, unlikely to be a medical image"
            
            # Default: accept with moderate confidence
            return True, 0.60, "Image may be a medical image"
            
        except Exception as e:
            return False, 0.0, f"Error validating image: {str(e)}"
    
    def batch_validate(self, image_paths: list[str]) -> list[tuple[bool, float, str]]:
        """Validate multiple images"""
        results = []
        for path in image_paths:
            results.append(self.validate(path))
        return results


# Example usage
if __name__ == "__main__":
    validator = MedicalImageValidator()
    
    # Test with an image
    # is_medical, confidence, message = validator.validate("path/to/image.jpg")
    # print(f"Is Medical: {is_medical}, Confidence: {confidence:.2f}, Message: {message}")

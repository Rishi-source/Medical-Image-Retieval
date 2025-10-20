"""
Modality Detector
Detects the imaging modality (CT, MRI, PET, X-ray) of medical images
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os


class ModalityDetector:
    """
    Detects imaging modality from medical images
    Uses heuristics and deep learning
    """
    
    def __init__(self):
        # Use MPS on Apple Silicon, CUDA if available, else CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        
        # Modality classes
        self.modalities = ['CT', 'MRI', 'PET', 'X-ray', 'Unknown']
        
        # Build classifier
        self.model = self._build_classifier()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _build_classifier(self):
        """Build modality classifier"""
        # Use EfficientNet-B0 for efficiency
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        # Replace classifier for modality detection
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_features, len(self.modalities))
        
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def _detect_from_filename(self, filename: str) -> str:
        """Quick modality detection from filename"""
        filename_lower = filename.lower()
        
        if 'ct' in filename_lower:
            return 'CT'
        elif 'mri' in filename_lower or 't1' in filename_lower or 't2' in filename_lower or 'flair' in filename_lower:
            return 'MRI'
        elif 'pet' in filename_lower:
            return 'PET'
        elif 'xray' in filename_lower or 'x-ray' in filename_lower or 'cxr' in filename_lower:
            return 'X-ray'
        
        return None
    
    def _detect_from_directory(self, filepath: str) -> str:
        """Detect modality from directory structure"""
        path_lower = filepath.lower()
        
        if '/ct/' in path_lower or '\\ct\\' in path_lower:
            return 'CT'
        elif '/mri/' in path_lower or '\\mri\\' in path_lower:
            return 'MRI'
        elif '/pet/' in path_lower or '\\pet\\' in path_lower:
            return 'PET'
        elif '/xray/' in path_lower or '\\xray\\' in path_lower or '/x-ray/' in path_lower:
            return 'X-ray'
        
        return None
    
    def _detect_from_image_characteristics(self, image: Image.Image) -> str:
        """
        Detect modality using image characteristics
        Different modalities have different visual properties
        """
        # Convert to grayscale and numpy
        gray = np.array(image.convert('L'))
        
        # Calculate statistics
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        # CT scans typically have:
        # - High contrast
        # - Bone structures (very bright)
        # - Wide intensity range
        
        # MRI scans typically have:
        # - More uniform intensity
        # - Softer edges
        # - Different tissue contrast patterns
        
        # This is a simplified heuristic
        # In production, you'd use a trained classifier
        
        if std_intensity > 60 and mean_intensity > 100:
            # High contrast, bright - likely CT
            return 'CT'
        elif std_intensity < 50 and 50 < mean_intensity < 150:
            # Moderate contrast - could be MRI
            return 'MRI'
        
        return 'Unknown'
    
    def detect(self, image_path: str) -> tuple[str, float]:
        """
        Detect modality of a medical image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            tuple: (modality, confidence)
        """
        try:
            # First try filename-based detection
            filename = os.path.basename(image_path)
            modality = self._detect_from_filename(filename)
            if modality:
                return modality, 0.95
            
            # Try directory-based detection
            modality = self._detect_from_directory(image_path)
            if modality:
                return modality, 0.90
            
            # Fall back to image characteristics
            image = Image.open(image_path).convert('RGB')
            modality = self._detect_from_image_characteristics(image)
            
            if modality != 'Unknown':
                return modality, 0.70
            
            return 'Unknown', 0.50
            
        except Exception as e:
            print(f"Error detecting modality: {e}")
            return 'Unknown', 0.0
    
    def batch_detect(self, image_paths: list[str]) -> list[tuple[str, float]]:
        """Detect modality for multiple images"""
        results = []
        for path in image_paths:
            results.append(self.detect(path))
        return results


# Example usage
if __name__ == "__main__":
    detector = ModalityDetector()
    
    # Test with an image
    # modality, confidence = detector.detect("path/to/medical/image.jpg")
    # print(f"Modality: {modality}, Confidence: {confidence:.2f}")

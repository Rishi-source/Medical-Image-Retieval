"""
BiomedCLIP Feature Extractor
Uses BiomedCLIP model pre-trained on 15M+ medical image-text pairs
Provides state-of-the-art medical image embeddings
"""

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

try:
    import open_clip
    BIOMEDCLIP_AVAILABLE = True
except ImportError:
    BIOMEDCLIP_AVAILABLE = False
    print("Warning: open_clip not installed. Install with: pip install open-clip-torch")


class BiomedCLIPExtractor:
    """
    Extract features using BiomedCLIP model
    BiomedCLIP is trained on medical images and provides superior embeddings
    """
    
    def __init__(self, model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'):
        if not BIOMEDCLIP_AVAILABLE:
            raise ImportError("open_clip is required. Install with: pip install open-clip-torch")
        
        # Use MPS on Apple Silicon, CUDA if available, else CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("✓ BiomedCLIP using Apple Silicon GPU (MPS)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("✓ BiomedCLIP using NVIDIA GPU (CUDA)")
        else:
            self.device = torch.device("cpu")
            print("ℹ️  BiomedCLIP using CPU")
        
        try:
            print(f"Loading BiomedCLIP model: {model_name}")
            # Load BiomedCLIP model
            self.model, self.preprocess_train, self.preprocess_val = open_clip.create_model_and_transforms(
                model_name
            )
            self.tokenizer = open_clip.get_tokenizer(model_name)
            
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Get embedding dimension - try multiple methods
            try:
                # Method 1: Check if model has embed_dim attribute
                if hasattr(self.model, 'embed_dim'):
                    self.embedding_dim = self.model.embed_dim
                # Method 2: Check visual transformer output dimension
                elif hasattr(self.model.visual, 'output_dim'):
                    self.embedding_dim = self.model.visual.output_dim
                # Method 3: Check text projection dimension
                elif hasattr(self.model, 'text_projection') and self.model.text_projection is not None:
                    self.embedding_dim = self.model.text_projection.shape[1]
                # Method 4: Extract from a dummy image
                else:
                    dummy_image = torch.zeros(1, 3, 224, 224).to(self.device)
                    with torch.no_grad():
                        dummy_features = self.model.encode_image(dummy_image)
                    self.embedding_dim = dummy_features.shape[-1]
            except Exception as dim_error:
                print(f"Warning: Could not determine embedding dimension: {dim_error}")
                self.embedding_dim = 512  # Default CLIP dimension
            
            print(f"✓ BiomedCLIP loaded successfully (embedding_dim={self.embedding_dim})")
            
        except Exception as e:
            print(f"Error loading BiomedCLIP: {e}")
            print("Falling back to CLIP model...")
            # Fallback to standard CLIP if BiomedCLIP fails
            try:
                self.model, self.preprocess_train, self.preprocess_val = open_clip.create_model_and_transforms(
                    'ViT-B-32', 
                    pretrained='laion2b_s34b_b79k'
                )
                self.model = self.model.to(self.device)
                self.model.eval()
                self.embedding_dim = 512
                print(f"✓ Using standard CLIP as fallback (embedding_dim={self.embedding_dim})")
            except Exception as fallback_error:
                print(f"CLIP fallback also failed: {fallback_error}")
                raise ImportError("Could not load BiomedCLIP or CLIP. Using ResNet-50 instead.")
    
    def extract_features(self, image_path: str) -> np.ndarray:
        """
        Extract features from a single image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Feature vector (numpy array)
        """
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.preprocess_val(image).unsqueeze(0).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.model.encode_image(image_tensor)
                features = F.normalize(features, dim=-1)  # L2 normalize
            
            # Convert to numpy
            features = features.cpu().numpy().flatten()
            
            return features
            
        except Exception as e:
            print(f"Error extracting features from {image_path}: {e}")
            # Return zero vector on error
            return np.zeros(self.embedding_dim, dtype='float32')
    
    def extract_batch_features(self, image_paths: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Extract features from multiple images in batches
        
        Args:
            image_paths: List of image file paths
            batch_size: Number of images to process at once
            
        Returns:
            Feature matrix (numpy array)
        """
        all_features = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_images = []
            
            for path in batch_paths:
                try:
                    image = Image.open(path).convert('RGB')
                    image_tensor = self.preprocess_val(image)
                    batch_images.append(image_tensor)
                except Exception as e:
                    print(f"Error loading {path}: {e}")
                    # Add dummy tensor
                    batch_images.append(torch.zeros((3, 224, 224)))
            
            # Stack into batch
            batch_tensor = torch.stack(batch_images).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.model.encode_image(batch_tensor)
                features = F.normalize(features, dim=-1)
            
            all_features.append(features.cpu().numpy())
        
        return np.vstack(all_features)
    
    def extract_text_features(self, text: str) -> np.ndarray:
        """
        Extract features from text query (for future multi-modal search)
        
        Args:
            text: Text query
            
        Returns:
            Feature vector (numpy array)
        """
        try:
            text_tokens = self.tokenizer([text]).to(self.device)
            
            with torch.no_grad():
                text_features = self.model.encode_text(text_tokens)
                text_features = F.normalize(text_features, dim=-1)
            
            return text_features.cpu().numpy().flatten()
            
        except Exception as e:
            print(f"Error extracting text features: {e}")
            return np.zeros(self.embedding_dim, dtype='float32')


# Fallback: Use standard ResNet if BiomedCLIP is not available
class ResNetFallbackExtractor:
    """
    Fallback extractor using ResNet-50
    Used when BiomedCLIP is not available
    """
    
    def __init__(self):
        from torchvision import models, transforms
        
        # Use MPS on Apple Silicon, CUDA if available, else CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        
        # Load ResNet-50
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        model = torch.nn.Sequential(*list(model.children())[:-1])
        model = torch.nn.Sequential(
            model,
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten()
        )
        
        self.model = model.to(self.device)
        self.model.eval()
        
        self.embedding_dim = 2048
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def extract_features(self, image_path: str) -> np.ndarray:
        """Extract features using ResNet-50"""
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                features = self.model(image_tensor)
            
            features = features.cpu().numpy().flatten()
            features = features / (np.linalg.norm(features) + 1e-8)
            
            return features
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return np.zeros(self.embedding_dim, dtype='float32')


def create_feature_extractor(use_biomedclip: bool = True):
    """
    Factory function to create the appropriate feature extractor
    
    Args:
        use_biomedclip: Whether to use BiomedCLIP (True) or ResNet fallback (False)
        
    Returns:
        Feature extractor instance
    """
    if use_biomedclip and BIOMEDCLIP_AVAILABLE:
        try:
            return BiomedCLIPExtractor()
        except Exception as e:
            print(f"Failed to load BiomedCLIP: {e}")
            print("Falling back to ResNet-50")
            return ResNetFallbackExtractor()
    else:
        return ResNetFallbackExtractor()


# Example usage
if __name__ == "__main__":
    extractor = create_feature_extractor(use_biomedclip=True)
    print(f"Embedding dimension: {extractor.embedding_dim}")
    
    # Extract features from an image
    # features = extractor.extract_features("path/to/medical/image.jpg")
    # print(f"Feature shape: {features.shape}")

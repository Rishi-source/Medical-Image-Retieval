import torch
import cv2
import numpy as np
from PIL import Image
import kornia as K
import kornia.feature as KF

class ImageMatcher:
    def __init__(self):
        self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Matching using device: {self.device}")
        
        try:
            self.matcher = KF.LoFTR(pretrained='indoor')
            self.matcher = self.matcher.to(self.device).eval()
            print("✓ LoFTR loaded successfully")
        except Exception as e:
            print(f"Warning: LoFTR failed to load: {e}")
            self.matcher = None
    
    def load_image(self, path):
        img = cv2.imread(path)
        if img is None:
            img = np.array(Image.open(path).convert('RGB'))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img, img_gray
    
    def filter_edge_matches(self, matches, w, h, border_threshold=0.15):
        """Remove matches near image borders - increased to 15% from edges"""
        filtered = []
        border_x = w * border_threshold
        border_y = h * border_threshold
        
        for m in matches:
            x1, y1 = m['x1'], m['y1']
            x2, y2 = m['x2'], m['y2']
            
            # Check BOTH points - both query and result must be away from borders
            if (border_x < x1 < w - border_x and border_y < y1 < h - border_y and
                border_x < x2 < w - border_x and border_y < y2 < h - border_y):
                filtered.append(m)
        
        return filtered
    
    def filter_with_ransac(self, matches, ransac_threshold=5.0):
        """Filter matches using RANSAC to remove geometric outliers"""
        if len(matches) < 4:
            return matches
        
        # Prepare points for RANSAC
        pts1 = np.float32([[m['x1'], m['y1']] for m in matches])
        pts2 = np.float32([[m['x2'], m['y2']] for m in matches])
        
        # Find homography with RANSAC
        try:
            H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, ransac_threshold)
            
            if mask is None:
                return matches
            
            # Filter matches based on RANSAC inliers
            filtered = [m for i, m in enumerate(matches) if mask[i][0] == 1]
            return filtered
        except:
            return matches
    
    def distribute_matches_spatially(self, matches, grid_size=5, max_per_cell=5):
        """Ensure matches are distributed across the image using grid-based sampling"""
        if len(matches) == 0:
            return matches
        
        # Get image bounds
        xs = [m['x1'] for m in matches]
        ys = [m['y1'] for m in matches]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        cell_width = (max_x - min_x) / grid_size
        cell_height = (max_y - min_y) / grid_size
        
        # Group matches by grid cell
        grid = {}
        for m in matches:
            cell_x = int((m['x1'] - min_x) / cell_width) if cell_width > 0 else 0
            cell_y = int((m['y1'] - min_y) / cell_height) if cell_height > 0 else 0
            cell_x = min(cell_x, grid_size - 1)
            cell_y = min(cell_y, grid_size - 1)
            
            key = (cell_x, cell_y)
            if key not in grid:
                grid[key] = []
            grid[key].append(m)
        
        # Sample top matches from each cell
        distributed = []
        for cell_matches in grid.values():
            # Sort by confidence and take top N
            cell_matches.sort(key=lambda x: x['confidence'], reverse=True)
            distributed.extend(cell_matches[:max_per_cell])
        
        # Sort by confidence
        distributed.sort(key=lambda x: x['confidence'], reverse=True)
        return distributed
    
    def filter_by_distance(self, matches, max_distance_ratio=0.5):
        """Remove matches where correspondence distance is too large"""
        if len(matches) == 0:
            return matches
        
        filtered = []
        for m in matches:
            dx = m['x2'] - m['x1']
            dy = m['y2'] - m['y1']
            distance = np.sqrt(dx*dx + dy*dy)
            
            # Calculate image diagonal
            img_diag = np.sqrt((m['x1']**2 + m['y1']**2))
            
            # Filter if distance is reasonable
            if img_diag > 0 and distance / img_diag < max_distance_ratio:
                filtered.append(m)
            elif img_diag == 0:  # Avoid division by zero
                filtered.append(m)
        
        return filtered
    
    def create_grid_matches(self, w, h, grid_size=8):
        """Create a regular grid of matches for highly similar images"""
        matches = []
        step_x = w / (grid_size + 1)
        step_y = h / (grid_size + 1)
        
        for i in range(1, grid_size + 1):
            for j in range(1, grid_size + 1):
                x = int(step_x * i)
                y = int(step_y * j)
                matches.append({
                    'x1': float(x),
                    'y1': float(y),
                    'x2': float(x),
                    'y2': float(y),
                    'confidence': 0.95  # High confidence for grid matches
                })
        
        return matches
    
    def match_images(self, path1, path2, conf_threshold=0.5):
        """
        Match images with advanced filtering
        
        Args:
            path1: Path to first image
            path2: Path to second image
            conf_threshold: Minimum confidence threshold (default: 0.5)
        """
        if self.matcher is None:
            return self._fallback_matching(path1, path2)
        
        img1, gray1 = self.load_image(path1)
        img2, gray2 = self.load_image(path2)
        
        h1, w1 = gray1.shape
        h2, w2 = gray2.shape
        
        # Check if images are nearly identical
        diff = cv2.absdiff(gray1, gray2)
        similarity = 1.0 - (np.mean(diff) / 255.0)
        
        print(f"Image similarity: {similarity:.3f}")
        
        # If images are >98% similar, use grid matching instead
        if similarity > 0.98:
            print("Images are nearly identical - using grid matching")
            matches = self.create_grid_matches(w1, h1, grid_size=8)
            stats = self._compute_statistics(matches, w1, h1, w2, h2)
            return {
                'all_matches': matches,
                'top_50': matches[:50],
                'statistics': stats,
                'image1_size': {'width': w1, 'height': h1},
                'image2_size': {'width': w2, 'height': h2}
            }
        
        tensor1 = K.image_to_tensor(gray1, keepdim=False).float() / 255.
        tensor2 = K.image_to_tensor(gray2, keepdim=False).float() / 255.
        tensor1 = tensor1.to(self.device)
        tensor2 = tensor2.to(self.device)
        
        input_dict = {
            "image0": tensor1,
            "image1": tensor2
        }
        
        with torch.no_grad():
            correspondences = self.matcher(input_dict)
        
        mkpts0 = correspondences['keypoints0'].cpu().numpy()
        mkpts1 = correspondences['keypoints1'].cpu().numpy()
        confidence = correspondences['confidence'].cpu().numpy()
        
        # Initial confidence filtering
        mask = confidence > conf_threshold
        mkpts0 = mkpts0[mask]
        mkpts1 = mkpts1[mask]
        confidence = confidence[mask]
        
        # Convert to match dictionaries
        matches = []
        for i in range(len(mkpts0)):
            matches.append({
                'x1': float(mkpts0[i][0]),
                'y1': float(mkpts0[i][1]),
                'x2': float(mkpts1[i][0]),
                'y2': float(mkpts1[i][1]),
                'confidence': float(confidence[i])
            })
        
        print(f"Initial matches: {len(matches)}")
        
        # Apply advanced filtering
        if len(matches) > 0:
            # 1. Remove edge matches (15% from borders, check both points)
            matches = self.filter_edge_matches(matches, w1, h1, border_threshold=0.15)
            print(f"After edge filtering: {len(matches)}")
            
            # 2. RANSAC filtering for geometric consistency (more aggressive)
            if len(matches) >= 4:
                matches = self.filter_with_ransac(matches, ransac_threshold=3.0)
                print(f"After RANSAC filtering: {len(matches)}")
            
            # 3. Filter by distance
            matches = self.filter_by_distance(matches, max_distance_ratio=0.3)
            print(f"After distance filtering: {len(matches)}")
            
            # 4. Ensure spatial distribution (more cells, fewer per cell)
            matches = self.distribute_matches_spatially(matches, grid_size=6, max_per_cell=5)
            print(f"After spatial distribution: {len(matches)}")
        
        # If we have too few matches after filtering, try grid matching
        if len(matches) < 10 and similarity > 0.9:
            print(f"Too few matches ({len(matches)}) for similar images - using grid")
            matches = self.create_grid_matches(w1, h1, grid_size=6)
        
        # Sort by confidence
        sorted_matches = sorted(matches, key=lambda x: x['confidence'], reverse=True)
        
        # Limit to reasonable number
        max_matches = 100
        if len(sorted_matches) > max_matches:
            sorted_matches = sorted_matches[:max_matches]
            print(f"Limited to top {max_matches} matches")
        
        stats = self._compute_statistics(sorted_matches, w1, h1, w2, h2)
        
        return {
            'all_matches': sorted_matches,
            'top_50': sorted_matches[:50],
            'statistics': stats,
            'image1_size': {'width': w1, 'height': h1},
            'image2_size': {'width': w2, 'height': h2}
        }
    
    def _compute_statistics(self, matches, w1, h1, w2, h2):
        if not matches:
            return {
                'total': 0,
                'high_conf': 0,
                'medium_conf': 0,
                'low_conf': 0,
                'avg_confidence': 0,
                'coverage': 0
            }
        
        confidences = [m['confidence'] for m in matches]
        high_conf = sum(1 for c in confidences if c > 0.8)
        medium_conf = sum(1 for c in confidences if 0.5 <= c <= 0.8)
        low_conf = sum(1 for c in confidences if c < 0.5)
        
        points = np.array([[m['x1'], m['y1']] for m in matches])
        covered_area = len(np.unique(points // 50, axis=0)) / ((w1 // 50) * (h1 // 50))
        
        return {
            'total': len(matches),
            'high_conf': high_conf,
            'medium_conf': medium_conf,
            'low_conf': low_conf,
            'avg_confidence': float(np.mean(confidences)),
            'coverage': float(covered_area * 100)
        }
    
    def _fallback_matching(self, path1, path2):
        """Fallback to ORB if LoFTR unavailable"""
        img1, gray1 = self.load_image(path1)
        img2, gray2 = self.load_image(path2)
        
        orb = cv2.ORB_create(nfeatures=500)
        kp1, des1 = orb.detectAndCompute(gray1, None)
        kp2, des2 = orb.detectAndCompute(gray2, None)
        
        if des1 is None or des2 is None:
            return {'all_matches': [], 'top_50': [], 'statistics': self._compute_statistics([], 1, 1, 1, 1)}
        
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        raw_matches = bf.match(des1, des2)
        raw_matches = sorted(raw_matches, key=lambda x: x.distance)
        
        matches = []
        for m in raw_matches[:200]:
            pt1 = kp1[m.queryIdx].pt
            pt2 = kp2[m.trainIdx].pt
            conf = 1.0 - (m.distance / 256.0)
            
            if conf > 0.5:  # Higher threshold for ORB too
                matches.append({
                    'x1': float(pt1[0]),
                    'y1': float(pt1[1]),
                    'x2': float(pt2[0]),
                    'y2': float(pt2[1]),
                    'confidence': float(conf)
                })
        
        h1, w1 = gray1.shape
        h2, w2 = gray2.shape
        
        # Apply same filtering
        if len(matches) > 0:
            matches = self.filter_edge_matches(matches, w1, h1)
            if len(matches) >= 4:
                matches = self.filter_with_ransac(matches)
            matches = self.distribute_matches_spatially(matches)
        
        stats = self._compute_statistics(matches, w1, h1, w2, h2)
        
        return {
            'all_matches': matches,
            'top_50': matches[:50],
            'statistics': stats,
            'image1_size': {'width': w1, 'height': h1},
            'image2_size': {'width': w2, 'height': h2}
        }

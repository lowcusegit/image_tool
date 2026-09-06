# image_tool/src/similarity_search.py

# image_tool/src/similarity_search.py (UPDATED)

# image_tool/src/similarity_search.py

import os
import numpy as np
from typing import List, Dict, Tuple
from image_hasher import calculate_phash
from sift_extractor import extract_sift_features
import cv2

# Configuration
# Threshold for Lowe's Ratio Test: A common value is 0.7 to 0.8
RATIO_THRESHOLD = 0.8 
# Minimum number of good matches required for an image to be considered similar
MIN_MATCHES_FOR_SIMILARITY = 5 

class ImageFeatureDatabase:
    """
    Manages the storage and search functionality for image features.
    """
    def __init__(self):
        # Stores image_filename -> (keypoints, descriptors)
        self.database: Dict[str, Tuple[List[np.float32], np.ndarray]] = {}

    def add_image_to_database(self, image_path: str, keypoints: List[np.float32], descriptors: np.ndarray):
        """Stores the extracted SIFT data."""
        self.database[os.path.basename(image_path)] = (keypoints, descriptors)
        print(f"Database updated with: {os.path.basename(image_path)}")

    def _euclidean_distance(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculates the Euclidean distance between two descriptor vectors."""
        return np.linalg.norm(vec1 - vec2)

    def find_best_matches(self, query_descs: np.ndarray, db_descs: np.ndarray) -> List[Dict]:
        """
        Finds the best matches between two descriptor arrays using a brute-force approach
        and applies Lowe's Ratio Test for filtering.
        """
        if query_descs.shape[0] == 0 or db_descs.shape[0] == 0:
            return []

        # Use Brute-Force Matcher (BFMatcher) from OpenCV
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        
        # Find the top 2 matches for every query descriptor
        matches = matcher.knnMatch(query_descs, db_descs, k=2)
        
        good_matches = []

        # Apply Lowe's Ratio Test
        for m, n in matches:
            # REVISION 2: Using the user's suggested formula for the ratio check
            if m.distance < n.distance * RATIO_THRESHOLD:
                good_matches.append(m)

        return good_matches


    def search_similarity(self, query_image_path: str) -> List[Dict]:
        """
        Searches the database for images similar to the query image using
        Lowe's Ratio Test for filtering.
        
        Returns:
            A list of dictionaries containing the filename, match ratio, 
            average distance, and composite score, sorted by lowest score (best match).
        """
        # 1. Extract features from the query image
        q_kpts, q_descs = extract_sift_features(query_image_path)
        
        if q_descs is None:
            return []

        results = []
        
        # 2. Iterate through the entire database
        for db_filename, (db_kpts, db_descs) in self.database.items():
            # Skip searching against itself
            if db_filename == os.path.basename(query_image_path):
                continue

            # 3. Find potential matches using the robust matching method
            matches = self.find_best_matches(q_descs, db_descs)
            
            if matches:
                num_good_matches = len(matches)
                num_query_matches = q_descs.shape[0]
                
                # Calculate metrics
                avg_distance = np.mean([m.distance for m in matches])
                # Match Ratio: (Number of good matches) / (Total descriptors in query)
                match_ratio = num_good_matches / num_query_matches
                
                # REVISION 3: Composite Score Calculation
                # Lower score is better. Score = (Average Distance) / (Match Ratio)
                # This prioritizes images that have both a small distance AND a high match ratio.
                composite_score = avg_distance / match_ratio

                results.append({
                    'filename': db_filename,
                    'good_matches_count': num_good_matches,
                    'ratio': match_ratio,
                    'distance_avg': avg_distance,
                    'composite_score': composite_score
                })

        # 4. Sort results by the composite score in ASCENDING order
        results.sort(key=lambda x: x['composite_score'])
        
        return results

# --- Example Usage ---
if __name__ == '__main__':

    db = ImageFeatureDatabase()
    db_image_path = ["image_tool\\test_image\\438831282.jpg", "image_tool\\test_image\\549874944.jpg"]

    for img_path in db_image_path:
        kpts, descs = extract_sift_features(img_path)
        db.add_image_to_database(img_path, kpts, descs)

    
    results = db.search_similarity("./test_image/test_image.jpg")
    for res in results:
        # print(f"Filename: {res['filename']}, Score: {res['similarity_score']:.4f}")
        print(f"Filename: {res['filename']}, Good Matches: {res['good_matches_count']}, Match Ratio: {res['ratio']:.4f}, Avg Distance: {res['distance_avg']:.4f}, Composite Score: {res['composite_score']:.4f}")

    # This block is for demonstration and requires the database to be populated first.
    
    # Example: Setup
    # db = ImageFeatureDatabase()
    # db.add_image_to_database("path/to/image1.jpg", kpts1, descs1)
    # db.add_image_to_database("path/to/image2.jpg", kpts2, descs2)
    
    # results = db.search_similarity("path/to/query_image.jpg")
    # for res in results:
    #     print(f"Filename: {res['filename']}, Score: {res['similarity_score']:.4f}")
    # pass

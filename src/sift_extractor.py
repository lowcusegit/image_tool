# image_tool/src/sift_extractor.py

import cv2
import numpy as np
from typing import List, Dict, Tuple

def extract_sift_features(image_path: str) -> Tuple[List[np.float32], List[np.float32]]:
    """
    Extracts keypoints and descriptors from an image using SIFT.

    Args:
        image_path: The full path to the image file.

    Returns:
        A tuple containing:
        - keypoints: A list of keypoint coordinates (x, y).
        - descriptors: A NumPy array of the SIFT feature vectors.
    """
    try:
        # 1. Load the image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Error: Could not read image at {image_path}")
            return [], []
        
        # 2. Initialize SIFT detector
        # Use a good number of neighbors and a scale factor appropriate for your image size
        sift = cv2.SIFT_create()
        
        # 3. Find keypoints and compute descriptors
        keypoints, descriptors = sift.detectAndCompute(img, None)
        
        print(f"Successfully extracted SIFT features from {image_path}.")
        
        return keypoints, descriptors

    except Exception as e:
        print(f"An error occurred during SIFT extraction for {image_path}: {e}")
        return [], []

if __name__ == '__main__':
    # Simple test block for the SIFT extractor
    # NOTE: Requires an image file.
    
    DUMMY_IMAGE_PATH = "test_image.jpg" 
    
    print("--- Testing SIFT Feature Extractor ---")
    
    kpts, descs = extract_sift_features(DUMMY_IMAGE_PATH)
    
    if kpts and descs is not None:
        print(f"✅ SIFT Extraction Successful for {DUMMY_IMAGE_PATH}")
        print(f"Keypoints found: {len(kpts)}")
        # Descriptors are typically N x 128 floats
        print(f"Descriptor shape: {descs.shape}")
    else:
        print(f"❌ SIFT Extraction Failed for {DUMMY_IMAGE_PATH}.")

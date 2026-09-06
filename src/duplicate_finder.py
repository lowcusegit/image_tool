# image_tool/src/duplicate_finder.py

import os
from typing import List, Dict
from PIL import Image
import imagehash
from image_hasher import calculate_phash

# Configuration
TARGET_FOLDER = "image_tool\\test_image"#"./test_images"  # You must create this folder and put images here
# Threshold: Lower number means higher similarity (more likely duplicates)
# A value of 5 is a good starting point for many small images. Adjust based on results.
SIMILARITY_THRESHOLD = 10#5 

def find_duplicates(folder_path: str, threshold: int) -> List[tuple]:
    """
    Scans a folder, calculates pHashes for all images, and returns pairs 
    of images that are within the similarity threshold.

    Args:
        folder_path: The directory to scan.
        threshold: The maximum allowed Hamming distance for a pair to be flagged as duplicates.

    Returns:
        A list of tuples, where each tuple contains two file paths of duplicate images.
    """
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', 'webp'))]
    
    if len(image_files) < 2:
        print(f"Not enough images found in {folder_path}. Need at least 2 images to compare.")
        return []

    print(f"Found {len(image_files)} images to process.")
    print(f"Similarity Threshold set to: {threshold}")
    
    # Step 1: Calculate hashes for all images
    image_hashes: Dict[str, imagehash.ImageHash] = {}
    for filename in image_files:
        full_path = os.path.join(folder_path, filename)
        print(f"Processing: {filename}...")
        hash_obj = calculate_phash(full_path)
        if hash_obj:
            image_hashes[filename] = hash_obj
        else:
            print(f"Skipping hash calculation for {filename} due to error.")

    if len(image_hashes) < 2:
        print("Could not process enough images to find duplicates.")
        return []

    # Step 2: Compare all unique pairs
    duplicates_found = []
    file_list = list(image_hashes.keys())
    
    # Iterate through the list using nested loops (O(N^2) - simple but effective for small sets)
    for i in range(len(file_list)):
        for j in range(i + 1, len(file_list)):
            file1_name = file_list[i]
            file2_name = file_list[j]
            hash1 = image_hashes[file1_name]
            hash2 = image_hashes[file2_name]
            
            # Calculate Hamming Distance
            distance = hash1 - hash2
            
            if distance <= threshold:
                duplicates_found.append((file1_name, file2_name))
                print(f"--- DUPLICATE FOUND ---")
                print(f"({file1_name} vs {file2_name}) -> Distance: {distance} (Threshold: {threshold})")

    return duplicates_found

if __name__ == '__main__':
    # Example execution block
    
    # NOTE: Before running this, create a folder named 'test_images' and place 
    # your images (e.g., image_a.jpg, image_b.jpg) inside it.
    
    if not os.path.exists(TARGET_FOLDER):
        print(f"Error: Target folder '{TARGET_FOLDER}' does not exist. Please create it and add images.")
    else:
        results = find_duplicates(TARGET_FOLDER, SIMILARITY_THRESHOLD)
        
        print("\n=====================================")
        if results:
            print(f"✅ Scan Complete. Found {len(results)} potential duplicate pairs.")
        else:
            print("🔍 Scan Complete. No duplicate pairs found within the set threshold.")
        print("=====================================")


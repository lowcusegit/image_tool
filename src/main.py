# image_tool/src/main.py

import os
from image_loader import load_image
from image_hasher import calculate_phash
from duplicate_finder import find_duplicates
from sift_extractor import extract_sift_features
from similarity_search import ImageFeatureDatabase, MIN_MATCHES_FOR_SIMILARITY

# Configuration
TARGET_FOLDER = "./test_images" 
SIMILARITY_THRESHOLD = MIN_MATCHES_FOR_SIMILARITY
def build_feature_database(db: ImageFeatureDatabase, folder_path: str):
    """
    Iterates through the folder, loads images, extracts SIFT features, 
    and populates the feature database.
    """
    print("--- Building Feature Database ---")
    
    if not os.path.exists(folder_path):
        print(f"Error: Target folder '{folder_path}' does not exist. Please create it and add images.")
        return False

    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', 'webp'))]
    if len(image_files) == 0:
        print(f"No images found in {folder_path}.")
        return False

    print(f"Found {len(image_files)} images to process...")
    
    for filename in image_files:
        full_path = os.path.join(folder_path, filename)
        print(f"Processing: {filename}...")
        
        # 1. Load Image
        img = load_image(full_path)
        if img:
            # 2. Extract SIFT Features
            # IMPORT IS NOW CORRECTLY HANDLED HERE
            keypoints, descriptors = extract_sift_features(full_path)
            
            # 3. Add to Database
            db.add_image_to_database(full_path, keypoints, descriptors)
            
    print("\n✅ Database Build Complete.")
    return True


def run_duplicate_check(folder_path: str, threshold: int = 5):
    """
    Runs the duplicate detection feature, passing the threshold.
    """
    print("\n=====================================")
    print("--- Running Duplicate Detection (Phase 1) ---")
    print(f"Threshold set to: {threshold}")
    print("=====================================")
    
    # REVISION 3: Passing the threshold value to the function
    duplicates = find_duplicates(folder_path, threshold)
    
    if duplicates:
        print(f"\n🚨 ALERT: Found {len(duplicates)} potential duplicate pairs!")
        for file1, file2 in duplicates:
            print(f"  -> {file1} is similar to {file2}")
    else:
        print("\n✅ No duplicate pairs found within the similarity threshold.")


def run_similarity_search(db: ImageFeatureDatabase, query_image_path: str = None):
    """Runs the similarity search feature."""
    print("\n=====================================")
    print("--- Running Image Similarity Search (Phase 2) ---")
    print("=====================================")
    
    # Placeholder for user input/query logic
    query_path = query_image_path if query_image_path is not None else os.path.join(TARGET_FOLDER, "test_image.jpg") 
    
    if not os.path.exists(query_path):
        print(f"Skipping Search: Query image not found at {query_path}. Please add a query image for a full test.")
        return

    results = db.search_similarity(query_path)
    
    if results:
        print(f"\n🔍 Search complete. Found {len(results)} potential matches for {query_path}:")
        for res in results:
            print(f"  -> File: {res['filename']}")
            print(f"     Score (Lower is better): {res['composite_score']:.2f} | Ratio: {res['ratio']:.4f} | Avg Distance: {res['distance_avg']:.2f} | Good Matches: {res['good_matches_count']}")
    else:
        print("\n🔍 No potential matches found for the query image.")


if __name__ == "__main__":
    # 1. Initialize Database
    image_db = ImageFeatureDatabase()

    # 2. Build Database (Feature Extraction)
    if build_feature_database(image_db, TARGET_FOLDER):
        
        # 3. Run Duplicate Detection (Phase 1)
        # REVISION 3: Passing the SIMILARITY_THRESHOLD variable
        run_duplicate_check(TARGET_FOLDER, SIMILARITY_THRESHOLD)
        
        # 4. Run Similarity Search (Phase 2)
        query_image_path = "test_image.jpg"  # Example query image
        run_similarity_search(image_db, query_image_path=query_image_path)

    print("\n--- Project Execution Finished ---")

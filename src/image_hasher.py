# image_tool/src/image_hasher.py

from PIL import Image
import imagehash
from typing import Optional

def calculate_phash(image_path: str) -> Optional[imagehash.ImageHash]:
    """
    Loads an image and calculates its Perceptual Hash (pHash).

    Args:
        image_path: The full path to the image file.

    Returns:
        An imagehash.ImageHash object if successful, None otherwise.
    """
    try:
        img = Image.open(image_path)
        # pHash calculates the hash. We use 'phash' which is the standard perceptual hash.
        phash = imagehash.phash(img)
        return phash
    except FileNotFoundError:
        print(f"Error: File not found at {image_path}")
        return None
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None

def get_hamming_distance(hash1: imagehash.ImageHash, hash2: imagehash.ImageHash) -> int:
    """
    Calculates the Hamming distance between two image hashes.
    The Hamming distance is the number of differing bits between two hashes.
    """
    return hash1 - hash2
    # In imagehash, subtracting two ImageHash objects returns their Hamming distance.
    # This method is highly optimized and efficient.

if __name__ == '__main__':
    # Simple test block for the hasher
    print("--- Testing Perceptual Hasher ---")
    
    # NOTE: This requires a real image file.
    DUMMY_IMAGE_PATH = "test_image.jpg" 
    
    print(f"Attempting to calculate hash for: {DUMMY_IMAGE_PATH}")
    
    phash_result = calculate_phash(DUMMY_IMAGE_PATH)
    
    if phash_result:
        print(f"Hash calculated successfully! Hash type: {type(phash_result)}")
        print(f"Hash Value (first 8 chars): {str(phash_result)[:8]}...")
        
        # To truly test the distance, we would need a second image hash, 
        # but this confirms the core logic of pHash generation is working.
    else:
        print(f"Failed to calculate hash. Please ensure '{DUMMY_IMAGE_PATH}' exists.")

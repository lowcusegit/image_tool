# image_tool/src/image_loader.py

import os
from PIL import Image
from typing import Optional

def load_image(image_path: str) -> Optional[Image.Image]:
    """
    Loads an image from the given file path using PIL (Pillow).

    Args:
        image_path: The full path to the image file.

    Returns:
        A PIL Image object if successful, None otherwise.
    """
    if not os.path.exists(image_path):
        print(f"Error: File not found at {image_path}")
        return None

    try:
        img = Image.open(image_path)
        # Ensure the image is in RGB format for consistency
        if img.mode != 'RGB':
            img = img.convert('RGB')
        return img
    except IOError as e:
        print(f"Error opening or reading image {image_path}: {e}")
        return None

if __name__ == '__main__':
    # Simple test block to verify functionality
    print("--- Testing Image Loader ---")
    
    # NOTE: This test requires an actual image file to exist in a 'test_image' folder.
    # For now, we assume the user will provide one.
    DUMMY_IMAGE_PATH = "test_image.jpg" 
    
    loaded_img = load_image(DUMMY_IMAGE_PATH)
    
    if loaded_img:
        print(f"Successfully loaded image: {DUMMY_IMAGE_PATH}")
        print(f"Image Format: {loaded_img.format}, Size: {loaded_img.size}")
        # loaded_img.show() # Uncomment this line if you want it to display a window
    else:
        print(f"Failed to load image: {DUMMY_IMAGE_PATH}. Please ensure an image exists for testing.")

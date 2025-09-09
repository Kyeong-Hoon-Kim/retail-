from PIL import Image
import os

folder_path = "sft_imgs/"

for filename in os.listdir(folder_path):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp')):
        image_path = os.path.join(folder_path, filename)
        try:
            with Image.open(image_path) as img:
                print(f"{filename}: {img.size}")  # (width, height)
        except Exception as e:
            print(f"Failed to open {filename}: {e}")

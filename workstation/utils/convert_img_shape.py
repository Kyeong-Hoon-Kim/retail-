import os
from PIL import Image

# Paths
source_dir = 'sft_imgs'
target_dir = 'datasets'

# Create target directory if it doesn't exist
os.makedirs(target_dir, exist_ok=True)

# Loop through images 1.jpg to 225.jpg
for i in range(1, 226):
    src_path = os.path.join(source_dir, f"{i}.jpg")
    tgt_path = os.path.join(target_dir, f"{i}.jpg")

    if os.path.exists(src_path):
        img = Image.open(src_path).convert("RGB")
        img = img.resize((392, 392), Image.BICUBIC)  # or Image.LANCZOS for higher quality
        img.save(tgt_path)
    else:
        print(f"Warning: {src_path} does not exist!")

import os
import cv2

input_folder = "sft_imgs_original"
output_folder = "sft_imgs_reshaped_gray"
target_size = (196, 196)  # width, height

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Traverse all files in input folder
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: failed to read {img_path}")
            continue

        # Resize image
        resized_img = cv2.resize(img, target_size)

        # Convert to grayscale
        gray_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)

        # Save grayscale image to output folder with same filename
        save_path = os.path.join(output_folder, filename)
        cv2.imwrite(save_path, gray_img)
        print(f"Saved resized grayscale image: {save_path}")

print("All images processed.")

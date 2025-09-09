import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
img = cv2.imread('./sft_imgs/1.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB for matplotlib

# --------------------
# 1) Add Gaussian noise
# --------------------
mean = 0
sigma = 25
gaussian = np.random.normal(mean, sigma, img.shape).astype(np.float32)
noisy_img = img + gaussian
noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)

# --------------------
# 2) Denoise (median blur)
# --------------------
denoised_img = cv2.medianBlur(noisy_img, ksize=5)

# --------------------
# 3) Gaussian Blur
# --------------------
gaussian_blur = cv2.GaussianBlur(img, (5, 5), sigmaX=10)

# --------------------
# 4) Laplacian Filter (edge detection)
# --------------------
gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
laplacian = cv2.Laplacian(gray_img, cv2.CV_64F)
laplacian = cv2.convertScaleAbs(laplacian)

# Convert to 3 channels to match `img`
laplacian_color = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2RGB)

# Add to the original image (with clipping to avoid overflow)
sharpened = cv2.addWeighted(img, 1.0, laplacian_color, 1.0, 0)
gray_3ch = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
# --------------------
# Show all results
# --------------------
plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
plt.imshow(img)
plt.title('Original')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(noisy_img)
plt.title('Added Gaussian Noise')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(denoised_img)
plt.title('Denoised (Median Blur)')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(gaussian_blur)
plt.title('Gaussian Blur')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(sharpened, cmap='gray')
plt.title('Laplacian (Edges)')
plt.axis('off')

plt.tight_layout()
plt.show()




import cv2
import matplotlib.pyplot as plt

# Load original image
img = cv2.imread("./sft_imgs_original/1.jpg")
if img is None:
    raise FileNotFoundError("Image not found at ./sft_imgs/1.jpg")

# Convert BGR to RGB for matplotlib
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Original dimensions
original_height, original_width = img.shape[:2]

# List of scale factors (same idea as your size_list)
scale_factors = [1/4, 1/2, 2, 4, 6, 8, 10, 12]

# Plot: Original image first
plt.figure(figsize=(20, 5))
plt.subplot(1, len(scale_factors) + 1, 1)
plt.imshow(img_rgb)
plt.title(f"Original\n({original_width}×{original_height})")
plt.axis("off")

# Loop over scale factors
for idx, scale in enumerate(scale_factors, start=2):
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)

    # Resize to scaled size
    resized_img = cv2.resize(img_rgb, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

    # Restore back to original size
    restored_img = cv2.resize(resized_img, (original_width, original_height), interpolation=cv2.INTER_LINEAR)

    plt.subplot(1, len(scale_factors) + 1, idx)
    plt.imshow(restored_img)
    plt.title(f"Scale {scale}×\nRestored")
    plt.axis("off")

plt.tight_layout()
plt.show()

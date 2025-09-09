from utils.crop_img import crop_img, crop_by_layer
from utils import config
import glob
import os
from PIL import Image

def resize_with_aspect_ratio(img, max_size=540):
    w, h = img.size
    if max(w, h) <= max_size:
        return img
    scale = max_size / max(w, h)
    new_size = (int(w * scale), int(h * scale))
    return img.resize(new_size, Image.BICUBIC)

def get_item_total(filename):
    base = os.path.basename(filename)
    nums = list(map(int, base.replace(".jpg", "").split("_")))
    return sum(nums)

def sort_paths_by_modulo_group(image_paths, modulo=5):
    # Create buckets for each remainder group
    groups = {i: [] for i in range(modulo)}
    
    for path in image_paths:
        total = get_item_total(path)
        groups[total % modulo].append((total, path))
    
    # Sort each group by total sum
    for key in groups:
        groups[key].sort()

    # Concatenate in order: group 0, then 1, 2, ..., modulo-1
    sorted_paths = []
    for i in range(modulo):
        sorted_paths.extend([path for _, path in groups[i]])

    return sorted_paths


def load_images(exp_type):
    if config.exp_type == "case1_easy":
        image_paths = glob.glob("../imgs/minimal_exp_imgs/case1_easy/*.jpg")
    elif config.exp_type == "case1_hard":
        image_paths = glob.glob("../imgs/minimal_exp_imgs/case1_hard/*.jpg")
    elif config.exp_type == "case_3_by_3":
        image_paths = glob.glob("../imgs/case_3_by_3/*.jpg")
    else:
        name = config.exp_type
        modulo = int(name[-1])
        all_paths = glob.glob("../imgs/minimal_exp_imgs/*/*.jpg")
        image_paths = sort_paths_by_modulo_group(all_paths, modulo=modulo)    
    images = []
    labels = []

    for path in image_paths:
        try:
            img = Image.open(path).convert("RGB")
            img = resize_with_aspect_ratio(img)
            # img.save("./resize_img.jpg")
            images.append(img)

            filename = os.path.basename(path)  # e.g., "1_2_0_0.jpg"
            name_without_ext = os.path.splitext(filename)[0]  # "1_2_0_0"
            label = list(map(int, name_without_ext.split("_")))  # [1, 2, 0, 0]
            labels.append(label)

        except Exception as e:
            print(f"!!!! Skipping image {path} due to error: {e}")

    return images, labels
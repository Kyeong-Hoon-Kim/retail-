import os
import cv2
import time
from ultralytics import YOLO

# Load Model
# model = YOLO("./curr_best_models/yolov8_mask.pt")
# model = YOLO("./all_rknn_files/yolo_mask_2class.pt")
# model = YOLO("yolov8n_mask_2class_normal_32size.pt")
model = YOLO("./other_pt_files/yolov8n_mask_extra_data_224size.pt")


val_root = "./mask_dataset_2class_with_margin_split/val/"

# class names
class_names = model.names

print("Classes:", class_names)

total = 0
correct = 0

# For timing
total_inference_time = 0.0  # in seconds

for true_class in os.listdir(val_root):
    true_class_folder = os.path.join(val_root, true_class)
    if not os.path.isdir(true_class_folder):
        continue

    for filename in os.listdir(true_class_folder):
        img_path = os.path.join(true_class_folder, filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not read {img_path}")
            continue

        start_time = time.time()
        results = model.predict(img, verbose=False)
        end_time = time.time()

        inference_time = end_time - start_time
        total_inference_time += inference_time

        probs = results[0].probs
        pred_class_id = probs.top1
        pred_class_name = results[0].names[pred_class_id]

        is_correct = (pred_class_name == true_class)
        total += 1
        correct += int(is_correct)

        print(f"{filename}: GT={true_class}, Pred={pred_class_name}, Correct={is_correct}, Time={inference_time * 1000:.2f} ms")


accuracy = correct / total if total > 0 else 0.0
avg_inference_time_ms = (total_inference_time / total) * 1000 if total > 0 else 0.0

print(f"\nTotal: {total}, Correct: {correct}, Accuracy: {accuracy:.4f}")
print(f"Average inference time per image: {avg_inference_time_ms:.2f} ms")

import os
import cv2
import numpy as np
import time
from rknnlite.api import RKNNLite

# === Load RKNN model ===

rknn = RKNNLite()
INPUT_SIZE = 224
# yolov8n_mask_balanced_224.rknn # 오리지날 데이터에 밸런스만 맞춘것
# ret = rknn.load_rknn('yolov8n_mask_extra_data_224size.rknn') # 추가 데이터에 밸런스도 맞춘것
ret = rknn.load_rknn('./yolo_face_models/yolov8n_mask_enhanced_dataset_32size.rknn') #욜로에 데이터 추가하고 정제하고 훈련시킨것 (224사이즈 버전도 있음))
# 모바일넷에 데이터 추가하고 정제하고 훈련시킨것: mobilenetv2_2class_224x224.rknn
if ret != 0:
    print('Load RKNN failed')
    exit(ret)

ret = rknn.init_runtime()
if ret != 0:
    print('Init runtime failed')
    exit(ret)

print("RKNN model loaded and initialized.")

# === Class names ===
class_names = ["mask", "no_mask"]

print("Classes:", class_names)

# === Validation data ===
val_root = "./val"

total = 0
correct = 0

# For timing
total_inference_time = 0.0  # seconds

# === Loop ===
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

        input_size = INPUT_SIZE
        img_resized = cv2.resize(img, (input_size, input_size))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        # img_rgb = img_rgb.astype(np.uint8)
        img_input = np.expand_dims(img_rgb, 0)
        # Inference with timing
        start_time = time.time()
        outputs = rknn.inference(inputs=[img_input])
        end_time = time.time()

        inference_time = end_time - start_time
        total_inference_time += inference_time

        probs = outputs[0][0]
        # print("output: ", outputs)
        pred_class_id = np.argmax(probs)
        pred_class_name = class_names[pred_class_id]

        is_correct = (pred_class_name == true_class)
        total += 1
        correct += int(is_correct)
        if not is_correct:
            print(f"{filename}: GT={true_class}, Pred={pred_class_name}, Correct={is_correct}, Time={inference_time * 1000:.2f} ms")


accuracy = correct / total if total > 0 else 0.0
avg_inference_time_ms = (total_inference_time / total) * 1000 if total > 0 else 0.0

print(f"\nTotal: {total}, Correct: {correct}, Accuracy: {accuracy:.4f}")
print(f"Average inference time per image: {avg_inference_time_ms:.2f} ms")

rknn.release()

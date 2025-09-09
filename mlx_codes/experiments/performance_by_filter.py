import json
import time
from pathlib import Path

import cv2
from tqdm import tqdm

import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from mlx_vlm_repo.mlx_vlm.trainer.utils import apply_lora_layers  # if you use LoRA

# === Paths ===
model_path = "mlx-community/Qwen2.5-VL-3B-Instruct-8bit"
jsonl_path = "./mlx_train_data.jsonl"

# === Load model, config, processor ===
model, processor = load(model_path)
config = load_config(model_path)

# === Load your data ===
data = []
with open(jsonl_path, "r") as f:
    for line in f:
        entry = json.loads(line.strip())
        data.append(entry)

print(f"Loaded {len(data)} examples.")

# === Define Laplacian strengths to test ===
strength_list = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]

accuracy_list = []
time_list = []

# === Inference loop ===
total = len(data)

for strength in strength_list:
    print(f"\nEvaluating with Laplacian strength: {strength}")

    correct = 0
    mistakes = []
    start_time = time.time()

    for i, sample in tqdm(enumerate(data, 1), total=total):
        img_path = str(Path(jsonl_path).parent / sample["images"])
        messages = sample["messages"][:-1]
        gt_answer = sample["messages"][-1]["content"].strip()
        prompt = apply_chat_template(processor, config, messages, num_images=1)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Apply Laplacian
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        laplacian = cv2.Laplacian(gray_img, cv2.CV_64F)
        laplacian = cv2.convertScaleAbs(laplacian)
        laplacian_color = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2RGB)

        # Blend Laplacian with original based on strength
        sharpened = cv2.addWeighted(gray_img, 1.0, laplacian, strength, 0)
        sharpened = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB)
        img = sharpened


        # Run inference
        output = generate(
            model,
            processor,
            prompt,
            [img],
            verbose=False,
            temperature=0.0,
            top_p=0.9,
        )
        model_answer = output[0].strip()

        try:
            gt_num = int(gt_answer)
            pred_num = int(model_answer)
        except ValueError:
            gt_num = gt_answer
            pred_num = model_answer

        if gt_num == pred_num:
            correct += 1
        else:
            mistakes.append({
                "image": img_path,
                "gt": gt_answer,
                "pred": model_answer
            })

    print("\n=== Results ===")
    print(f"Strength: {strength}")
    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {correct / total:.2%}")
    print(f"Mistakes: {len(mistakes)}")
    print(f"Time: {time.time() - start_time:.2f} s")

    accuracy_list.append(correct / total)
    time_list.append(time.time() - start_time)

print("\n=== Finished ===")
print("Strength list:", strength_list)
print("Accuracies:", accuracy_list)
print("Times:", time_list)

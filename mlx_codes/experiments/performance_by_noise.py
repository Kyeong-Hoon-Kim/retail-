import json

import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from mlx_vlm_repo.mlx_vlm.trainer.utils import apply_lora_layers  # your LoRA utils
import cv2
from pathlib import Path
from tqdm import tqdm
import numpy as np

import time

# === Paths ===
model_path = "./qwen2.5-VL-7B-mlx"
# model_path = "mlx-community/Qwen2.5-VL-3B-Instruct-8bit"
# adapter_path = "./adapter_7B_1epoch_new_train"
# adapter_path = "./adapter_7B_2epoch_llm_only"
# adapter_path = "./lora-vision-llm-7B-10epoch"
# adapter_path = "./adapter_3B_2epoch_vision_llm"
# adapter_path = "./adapter_3B_5epoch_llm_only_reshaped"
# adapter_path = "./adapter_3B_5epoch_vision_llm_reshaped"
# adapter_path = "./adapter_3B_2epoch_llm_only"
jsonl_path = "./mlx_train_data.jsonl"

# === Load model, config, processor ===
model, processor = load(model_path)
config = load_config(model_path)

# === Apply LoRA ===
# model = apply_lora_layers(model, adapter_path)

# === Load your data ===
data = []
with open(jsonl_path, "r") as f:
    for line in f:
        entry = json.loads(line.strip())
        data.append(entry)

print(f"Loaded {len(data)} examples.")

# === Inference loop ===
total = len(data)
correct = 0
mistakes = []
# size_list = [14*2, 14*5, 14*8, 14*11, 14*14, 14*17, 14*20, 14*23, 14*26, 14*29, 14*32]
# size_list = [224]
noise_list = ["original", "gaussian noise", "denoise", "gaussian blurr", "laplacian", "BGR", "gray"]
noise_list = ["original", "laplacian", "gray"]
accuracy_list = []
time_list = []
for noise_type in noise_list:
    print("evaluating on img size: ", noise_type)
    correct = 0
    mistakes = []
    start_time = time.time()
    for i, sample in tqdm(enumerate(data, 1), total=len(data)):
        img_path = sample["images"]
        # Use absolute if needed
        img_path = str(Path(jsonl_path).parent / img_path)
        
        messages = sample["messages"][:-1]  # drop GT answer for prompt
        gt_answer = sample["messages"][-1]["content"].strip()
        
        prompt = apply_chat_template(processor, config, messages, num_images=1)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # print(img.shape)

        # img = cv2.GaussianBlur(img, (3, 3), 0)
        # cv2.imwrite("./curr_img.jpg", img)
        if noise_type == "original":
            pass
        elif noise_type == "gaussian noise":
            mean = 0
            sigma = 25
            gaussian = np.random.normal(mean, sigma, img.shape).astype(np.float32)
            noisy_img = img + gaussian
            noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
            img = noisy_img
        elif noise_type == "denoise":
            mean = 0
            sigma = 25
            gaussian = np.random.normal(mean, sigma, img.shape).astype(np.float32)
            noisy_img = img + gaussian
            noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
            denoised_img = cv2.medianBlur(noisy_img, ksize=5)
            img = denoised_img
        elif noise_type == "laplacian":
            gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            laplacian = cv2.Laplacian(gray_img, cv2.CV_64F)
            laplacian = cv2.convertScaleAbs(laplacian)

            # Convert to 3 channels to match `img`
            laplacian_color = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2RGB)

            # Add to the original image (with clipping to avoid overflow)
            sharpened = cv2.addWeighted(img, 1.0, laplacian_color, 1.0, 0)
            img = sharpened
        elif noise_type == "gaussian blurr":
            gaussian_blur = cv2.GaussianBlur(img, (5, 5), sigmaX=0)
            img = gaussian_blur
        elif noise_type == "BGR":
            img = cv2.imread(img_path)
        elif noise_type == "gray":
            gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            gray_3ch = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
            img = gray_3ch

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
        
        # print(f"[{i}] Image: {img_path}")
        # print(f" GT: {gt_answer} | Pred: {model_answer}")
        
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
    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {correct / total:.2%}")
    print(f"Mistakes: {len(mistakes)}")
    print(f"Time:  {time.time() - start_time}")
    time_list.append(time.time()-start_time)
    accuracy_list.append(correct/total)

print(noise_list)
print(accuracy_list)
print(time_list)
    # if mistakes:
        # print("\nWrong predictions:")
        # for m in mistakes:
            # print(f"- {m['image']}: GT={m['gt']} | Pred={m['pred']}")

import json

import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from mlx_vlm_repo.mlx_vlm.trainer.utils import apply_lora_layers
import cv2
from pathlib import Path
from tqdm import tqdm
from PIL import Image

import time

# === Paths ===
# model_path = "./qwen2.5-VL-7B-mlx"
model_path = "mlx-community/Qwen2.5-VL-3B-Instruct-8bit"

# adapter_path = "./adapter_7B_1epoch_new_train"
# adapter_path = "./adapter_7B_2epoch_llm_only"
# adapter_path = "./lora-vision-llm-7B-10epoch"
# adapter_path = "./adapter_3B_2epoch_vision_llm"
# adapter_path = "./adapter_3B_5epoch_llm_only_reshaped"
# adapter_path = "./adapter_3B_5epoch_vision_llm_reshaped"
# adapter_path = "./adapter_3B_2epoch_llm_only"
adapter_path = "./adapter_3B_5epoch_llm_gray_2"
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
size_list = [14*2, 14*5, 14*8, 14*11, 14*14, 14*17, 14*20, 14*23, 14*26, 14*29]
size_list = [196, 224, 256, 312, 396]
size_list = [28*10]
# size_list = [224]
accuracy_list = []
time_list = []
for img_size in size_list:
    print("evaluating on img size: ", img_size)
    correct = 0
    mistakes = []
    start_time = time.time()
    for i, sample in tqdm(enumerate(data, 1), total=len(data)):
        img_path = sample["images"]

        img_path = str(Path(jsonl_path).parent / img_path)
        
        messages = sample["messages"][:-1]  # drop GT
        gt_answer = sample["messages"][-1]["content"].strip()
        
        prompt = apply_chat_template(processor, config, messages, num_images=1)
        # img = Image.open(img_path)
        # img = img.resize((img_size, img_size))
        img = cv2.imread(img_path)
        # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # print(img.shape)
        # img = cv2.resize(img, (392, 392))
        # img = cv2.GaussianBlur(img, (3, 3), 0)
        # img = cv2.resize(img, (img_size, img_size))
        # cv2.imwrite("./curr_img.jpg", img)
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

print(size_list)
print(accuracy_list)
print(time_list)
    # if mistakes:
        # print("\nWrong predictions:")
        # for m in mistakes:
            # print(f"- {m['image']}: GT={m['gt']} | Pred={m['pred']}")

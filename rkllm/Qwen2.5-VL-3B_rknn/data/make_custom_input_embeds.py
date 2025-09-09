import torch
import os
import torchvision.transforms as T
from PIL import Image
import json
import numpy as np
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

# Load model and processor
path = '../saved_models/qwen2.5-vl-3b-lora-pretrained'

base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True,
    trust_remote_code=True
)

model = PeftModel.from_pretrained(
    base_model,
    path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).eval()

# model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     path, torch_dtype="auto", device_map="cpu",
#     low_cpu_mem_usage=True,
#     trust_remote_code=True).eval()

processor = AutoProcessor.from_pretrained(
    path,
    trust_remote_code=True
)

# Load new-format dataset
with open("datasets.json", 'r') as f:
    datasets = [json.loads(line) for line in f]

# Prepare image embeddings
os.makedirs("inputs_embeds", exist_ok=True)

for data in tqdm(datasets[:10]):
    messages = data["messages"]

    # Extract image path from user message
    user_msg = next(m for m in messages if m["role"] == "user")
    image_info = next(c for c in user_msg["content"] if c["type"] == "image")
    image_path = image_info["image"]
    image_name = os.path.splitext(os.path.basename(image_path))[0]

    # Load image
    image = Image.open(image_path).convert("RGB")

    # Prepare conversation for processor
    text_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[text_prompt], images=[image], padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)

    # Embed input tokens
    # print("model 구조: ", model.model.model)
    inputs_embeds = model.model.model.embed_tokens(inputs["input_ids"])
    # inputs_embeds = model.model.model.language_model.embed_tokens(inputs["input_ids"])
    # inputs_embeds = model.model.model.transformer.wte(inputs["input_ids"])
    # pixel_values = inputs["pixel_values"].type(model.visual.get_dtype())
    pixel_values = inputs["pixel_values"].to(dtype=model.dtype)
    image_mask = inputs["input_ids"] == model.config.image_token_id

    # Get image embeddings
    image_embeds = model.visual(pixel_values, grid_thw=inputs["image_grid_thw"]).to(inputs_embeds.device)
    inputs_embeds[image_mask] = image_embeds

    # Save embeddings
    np.save(f"./inputs_embeds/{image_name}.npy", inputs_embeds.to(dtype=torch.float16).cpu().detach().numpy())



# Write output json
with open('./inputs_smallest.json', 'w') as json_file:
    json_file.write('[\n')
    first = True
    for data in datasets[:10]:
        user_msg = next(m for m in data["messages"] if m["role"] == "user")
        image_info = next(c for c in user_msg["content"] if c["type"] == "image")
        image_name = os.path.splitext(os.path.basename(image_info["image"]))[0]

        # Extract assistant's reply
        target = next(m for m in data["messages"] if m["role"] == "assistant")["content"]

        input_embed = np.load(f"./inputs_embeds/{image_name}.npy")
        input_dict = {
            "input_embed": input_embed.tolist(),
            "target": target
        }
        if not first:
            json_file.write(',\n')
        else:
            first = False
        json.dump(input_dict, json_file)
    json_file.write('\n]')

print("Done")

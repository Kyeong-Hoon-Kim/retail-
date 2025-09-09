import os
from PIL import Image
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, Qwen2VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
# from utils import config
from peft import PeftModel
device = "cuda" if torch.cuda.is_available() else "cpu"


torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()


# model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     config.model_path,
#     # "Qwen/Qwen2.5-VL-3B-Instruct",
#     torch_dtype="auto",
#     device_map="auto"
# )
# # model = Qwen2VLForConditionalGeneration.from_pretrained(
# #     config.model_path,
# #     torch_dtype="auto",
# #     device_map="auto"
# # )
# processor = AutoProcessor.from_pretrained(config.model_path)

model_size = "7B" # "3B" # "32B"

if model_size == "3B":
    print("Loading base model...")
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(
        base_model,
        "./qwen2.5-vl-3b-lora-final",
        torch_dtype=torch.bfloat16,
    )

    # model = model.merge_and_unload() 
    # model.save_pretrained("./qwen2.5-vl-3b-lora-merged")
    # Load processor
    processor = AutoProcessor.from_pretrained(
        "./qwen2.5-vl-3b-lora-final",
        trust_remote_code=True
    )

    print("Model loaded successfully!")

if model_size == "7B":
    print("Loading base model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        # torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    # model = model.merge_and_unload() 
    # model.save_pretrained("./qwen2.5-vl-3b-lora-merged")
    # Load processor
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        trust_remote_code=True
    )

    print("Model loaded successfully!")



if model_size == "32B":
    print("Loading base model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-32B-Instruct-AWQ",
        device_map="auto",
        trust_remote_code=True
    )

    # model = model.merge_and_unload() 
    # model.save_pretrained("./qwen2.5-vl-3b-lora-merged")
    # Load processor
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-32B-Instruct-AWQ",
        trust_remote_code=True
    )

    print("Model loaded successfully!")
# processor.save_pretrained("./qwen2.5-vl-3b-lora-merged")






# def show_samples(example_data, instruct_prompt) -> str:
#     img = example_data[0]
#     label = example_data[1]
#     messages = [
#         {"role": "system", "content": instruct_prompt},
#         {"role": "user", "content": [{"type": "text", "text": f"Here is an image example of {label}"}, {"type": "image", "image": img}]}
#     ]
#     text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     image_inputs, video_inputs = process_vision_info(messages)
#     inputs = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to(device)

#     # with torch.no_grad():
#     #     generated_ids = model.generate(**inputs, max_new_tokens=1024, temperature=0.2, top_p=0.9)
#     # output = processor.batch_decode(generated_ids[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
#     return

# --- Load Sample Images and Labels ---
# def load_example_images(sample_dir, label_map):
#     examples = []
#     for filename in os.listdir(sample_dir):
#         filepath = os.path.join(sample_dir, filename)
#         if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
#             continue
#         if filename not in label_map:
#             print(f"[SKIPPED] No label for {filename}")
#             continue
#         img = Image.open(filepath).convert("RGB")
#         label = label_map[filename]
#         examples.append((img, label))
#     return examples

# def load_example_images(sample_dir, label_map, types=None):
    
#     examples = []
#     for filename in os.listdir(sample_dir):
#         filepath = os.path.join(sample_dir, filename)

#         if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
#             continue
#         if filename not in label_map:
#             print(f"[SKIPPED] No label for {filename}")
#             continue

#         label = label_map[filename]
        
#         # If filtering by type, skip labels that don't match
#         if types and (label != "0 (nothing)"):
#             if not any(t in label.lower() for t in types):
#                 continue

#         img = Image.open(filepath).convert("RGB")
#         examples.append((img, label))
#     return examples


# # Define your labels here
# label_map = {
#     "2c.jpg": "2 cans",
#     # "1b_2.jpg": "1 bottle",
#     "1c.jpg": "1 can",
#     # "0.jpg": "0 (nothing)",
#     "2chip.jpg": "2 chips",
#     "1chip.jpg": "1 chip",
#     "2b.jpg": "2 bottles",
#     "0_2.jpg": "0 (nothing)",
#     "1b.jpg": "1 bottle",
#     # "2chip_2.jpg": "2 chips"
# }

# Load sample examples
# sample_dir = "../imgs/samples"
# example_images_with_labels = load_example_images(sample_dir, label_map)


# instruct_prompt = """
# <|im_start|>
# First, I will show you some example images of a shelf when it has 0, 1, and 2 items.
# Your job is to remember the difference, make sure you don't make a mistake when counting number of items in actual tasks.
# The sample images are shown as example to help you.
# <|im_end|>
# """
# Classify
# for data in example_images_with_labels:
#     show_samples(data, instruct_prompt)
# example_images_with_labels = load_example_images(sample_dir, label_map,['bottle'])
# print(example_images_with_labels)


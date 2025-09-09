""" Can Qwen-2.5-VL Properly return bounding box of certain object? 가 궁금해서 시도해본 파일 
    간단하게 질문 한개정도씩 특정 이미지에 시도해볼때 해당 파일에서 prompt만 변경해서 질문 해보는 용도
"""

import torch
from PIL import Image

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, Qwen2VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

device = "cuda" if torch.cuda.is_available() else "cpu"

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

print("Loading base model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-7B-Instruct",  # or 3B
    # "../qwen_models/qwen2.5-vl-7b-instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

processor = AutoProcessor.from_pretrained(
    "Qwen/Qwen2.5-VL-7B-Instruct", trust_remote_code=True
)

def generate_output():

    # start_mem = torch.cuda.memory_allocated()
    # start_peak = torch.cuda.max_memory_allocated()
    img = Image.open("cctv.png").convert("RGB")
    prompt = """
    <|im_start|>
    You will be given an image of a CCTV view in a retail store.
    Please list all the objects inside each of the retail shelf and give their bounding boxes in JSON. The objects could be a snack, noodle cup, bottle, etc.
    <|im_end|>
    """
    messages = [{"role": "system", "content": prompt}]

    messages.append({
        "role": "user",
        "content": [
            {"type": "image", "image": img}
        ]
    })

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=1024, temperature=0.2, top_p=0.9)
    output = processor.batch_decode(generated_ids[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

    print("Model output:", output)

generate_output()
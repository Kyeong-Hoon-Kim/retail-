import os
from PIL import Image
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel
device = "cuda" if torch.cuda.is_available() else "cpu"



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
    "../../../qwen_codes/qwen2.5-vl-3b-lora-final",
    torch_dtype=torch.bfloat16,
)
model.save_pretrained("./saved_models/qwen2.5-vl-3b-lora")

processor = AutoProcessor.from_pretrained(
    "./qwen2.5-vl-3b-lora-final",
    trust_remote_code=True
)

processor.save_pretrained("./saved_models/qwen2.5-vl-3b-lora")
print("Model loaded successfully!")

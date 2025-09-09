import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from utils import config
from utils.crop_img import crop_by_layer
from models.model_registry import model, processor

device = "cuda" if torch.cuda.is_available() else "cpu"



def analyze_output(prev_data, curr_data):
    if not prev_data or not curr_data:
        return "[WARNING] No data to reflect on."

    # prev_output = prev_data.strip()


    analysis_messages = [
        {"role": "system", "content": config.analysis_prompt},
        {"role": "user", "content": f"Previouse Data:\n {prev_data} \n Current Data:\n {curr_data}"}
    ]

    # Prepare input for second round (text-only)
    analysis_text = processor.apply_chat_template(analysis_messages, tokenize=False, add_generation_prompt=True)
    analysis_inputs = processor(
        text=[analysis_text],
        images=None,
        videos=None,
        padding=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        analysis_ids = model.generate(
            **analysis_inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.2,
            top_p=0.9
        )

    analysis_output = processor.batch_decode(
        analysis_ids[:, analysis_inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    return analysis_output.strip()

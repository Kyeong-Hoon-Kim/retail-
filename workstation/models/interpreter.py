import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from utils import config
from utils.crop_img import crop_by_layer
from models.model_registry import model, processor

device = "cuda" if torch.cuda.is_available() else "cpu"

def interpret_output(analyzed_output):

    interpret_messages = [
        {"role": "system", "content": config.interpret_prompt},
        {"role": "user", "content": f"Summarize data: \n {analyzed_output}"}
    ]

    # Prepare input for second round (text-only)
    interpret_text = processor.apply_chat_template(interpret_messages, tokenize=False, add_generation_prompt=True)
    interpret_inputs = processor(
        text=[interpret_text],
        images=None,
        videos=None,
        padding=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        interpret_ids = model.generate(
            **interpret_inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.2,
            top_p=0.9
        )

    interpret_output = processor.batch_decode(
        interpret_ids[:, interpret_inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    return interpret_output.strip()
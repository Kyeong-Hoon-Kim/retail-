import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from utils import config
from utils.crop_img import crop_by_layer, crop_by_place
from models.model_registry import model, processor

device = "cuda" if torch.cuda.is_available() else "cpu"


def generate_output(img1: Image.Image, img2: Image.Image, item) -> str:
    
    # Show samples before inference
    # for data in example_images_with_labels:
    #     show_samples(data, instruct_prompt)

    messages = [
        {"role": "system", "content": config.prompt2},
        {"role": "user", "content": [{"type": "text", "text": f"Now, here are images of {item}. There could be an {item} or nothing could be there."}, {"type": "image", "image": img1}, {"type": "image", "image": img2}]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=1024, temperature=0.2, top_p=0.9)
    output = processor.batch_decode(generated_ids[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return output[0].strip()


# Cropped an image into 9 places
def analyze_shelf_image2(img1: Image.Image, img2: Image.Image) -> list[str]:
    num_layers = 3
    if config.exp_type == "case_3_by_3":
        num_layers = 3
    
    cropped_layers1 = crop_by_place(img1, num_layers)
    cropped_layers2 = crop_by_place(img2, num_layers)
    # return [generate_output(layer) for layer in cropped_layers]
    return [generate_output(cropped_layers1[i], cropped_layers2[i], "can" if i < 3 else "bag of chips" if i < 6 else "water bottle") for i, layer in enumerate(cropped_layers1)]


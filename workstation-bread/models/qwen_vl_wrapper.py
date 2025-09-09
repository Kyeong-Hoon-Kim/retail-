import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from utils import config
from models.model_registry import model, processor

device = "cuda" if torch.cuda.is_available() else "cpu"


# def generate_output(img: Image.Image, item) -> str:
#     # for data in example_images_with_labels:
#     #     show_samples(data, instruct_prompt)
#     messages = [{"role": "system", "content": config.prompt}]

#     # Add few-shot examples
#     # example_images_with_labels = load_example_images(sample_dir, label_map, [item])
#     # for image, label in example_images_with_labels:
#     #     num_item = ""
#     #     if "0" in label:
#     #         num_item = "0"
#     #     elif "1" in label:
#     #         num_item = "1"
#     #     elif "2" in label:
#     #         num_item = "2"
#     #     messages.append({
#     #         "role": "user",
#     #         "content": [
#     #             {"type": "text", "text": f"Here is an example image of a shelf with {label}"},
#     #             {"type": "image", "image": image}
#     #         ]
#     #     }
#     #     )
#     #     messages.append({
#     #         "role": "assistant",
#     #         "content": num_item
#     #     })

#     # Add final task/query
#     # sample_dir = "../imgs/sample_full_img.jpg"
#     # sample_full_img =  Image.open(sample_dir).convert("RGB")
#     messages.append({
#         "role": "user",
#         "content": [
#             # {"type": "text", "text": "Now, here is an example image with full of items."},
#             # {"type": "image", "image": sample_full_img},
#             {"type": "image", "image": img}
#         ]
#     })
#     # messages = [
#     #     {"role": "system", "content": config.prompt},
        
#     #     {"role": "user", "content": [{"type": "text", "text": f"Here is an image of {item}"}, {"type": "image", "image": img}]}
#     # ]
#     text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     image_inputs, video_inputs = process_vision_info(messages)
#     inputs = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to(device)

#     with torch.no_grad():
#         generated_ids = model.generate(**inputs, max_new_tokens=1024, temperature=0.2, top_p=0.9)
#     output = processor.batch_decode(generated_ids[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
#     return output[0].strip()

# def analyze_shelf_image(img: Image.Image) -> list[str]:
#     num_layers = 3
#     if config.exp_type == "case_3_by_3":
#         num_layers = 3
    
#     cropped_layers = crop_by_place(img, num_layers)
#     # return [generate_output(layer) for layer in cropped_layers]
#     return [generate_output(layer, "can" if 0 < i < 3 else "chip" if i < 6 else "bottle") for i, layer in enumerate(cropped_layers)]


##################################################################################################
# Original code Start

def generate_output(img: Image.Image) -> str:

    # start_mem = torch.cuda.memory_allocated()
    # start_peak = torch.cuda.max_memory_allocated()

    messages = [{"role": "system", "content": config.prompt}]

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
        generated_ids = model.generate(**inputs, max_new_tokens=1024)
    output = processor.batch_decode(generated_ids[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)


    # end_mem = torch.cuda.memory_allocated()
    # end_peak = torch.cuda.max_memory_allocated()

    # print("실행 후 메모리 사용량 (MB):", (end_mem - start_mem) / 1024 / 1024)
    # print("최대 메모리 피크 (MB):", end_peak / 1024 / 1024)
    return output[0].strip()

def analyze_shelf_image(img: Image.Image) -> list[str]:
    # cropped_layers = crop_by_place(img)
    # return [generate_output(layer) for i, layer in enumerate(cropped_layers)]
    return generate_output(img)



def generate_output_by_items(ITEM_NAME, img: Image.Image) -> str:

    # start_mem = torch.cuda.memory_allocated()
    # start_peak = torch.cuda.max_memory_allocated()

    messages = [{"role": "system", "content": f"""<|im_start|>
    You will be given an image of {ITEM_NAME}. Output the total number of {ITEM_NAME}. Respond with only a number. If the tray or plate is empty, simply output 0. If unsure, otuput the number of objects with the same color as {ITEM_NAME}
    <|im_end|>"""}]
    # print(messages)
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
        generated_ids = model.generate(**inputs, max_new_tokens=1024)
    output = processor.batch_decode(generated_ids[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)


    # end_mem = torch.cuda.memory_allocated()
    # end_peak = torch.cuda.max_memory_allocated()

    # print("실행 후 메모리 사용량 (MB):", (end_mem - start_mem) / 1024 / 1024)
    # print("최대 메모리 피크 (MB):", end_peak / 1024 / 1024)
    return output[0].strip()


def analyze_item_image(ITEM_NAME, img: Image.Image) -> list[str]:
    return generate_output_by_items(ITEM_NAME, img)
# Original Code End
############################################


# 아래는 LoRa용 훈련 데이터 저장
# import os
# import json

# # Global counters and paths
# IMG_SAVE_DIR = "sft_imgs"
# JSON_SAVE_PATH = "sft_data.json"
# os.makedirs(IMG_SAVE_DIR, exist_ok=True)



# def analyze_shelf_image(img: Image.Image) -> list[str]:

#     cropped_layers = crop_by_place(img)
#     results = []
#     json_data = []

#     for i, layer in enumerate(cropped_layers):
#         output = generate_output(layer)
#         results.append(output)

#         # Save image as numbered jpg
#         img_num = analyze_shelf_image.img_counter
#         filename = f"{img_num}.jpg"
#         path = os.path.join(IMG_SAVE_DIR, filename)
#         layer.save(path)

#         # Append JSON entry
#         json_data.append({
#             "image_path": path,
#             "question": "how many items are in there?",
#             "answer": output
#         })

#         analyze_shelf_image.img_counter += 1

#     # Append or create JSON
#     if os.path.exists(JSON_SAVE_PATH):
#         with open(JSON_SAVE_PATH, "r") as f:
#             existing = json.load(f)
#     else:
#         existing = []

#     existing.extend(json_data)

#     with open(JSON_SAVE_PATH, "w") as f:
#         json.dump(existing, f, indent=2)

#     return results

# # Initialize count if running continuously
# if not hasattr(analyze_shelf_image, "img_counter"):
#     analyze_shelf_image.img_counter = 1
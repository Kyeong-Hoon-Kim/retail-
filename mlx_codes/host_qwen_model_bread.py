# Run with uvicorn host_qwen_model:app --host 0.0.0.0 --port 8051 --reload


import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from typing import Optional
import time

import cv2


# Paths # 위에가 7B 아래가 3B 모델
model_path = "./qwen2.5-VL-7B-mlx"
# model_path = "mlx-community/Qwen2.5-VL-3B-Instruct-8bit"

model, processor = load(model_path)
config = load_config(model_path)


def generate_output(img_path) -> str:
    image = [img_path]
    messages = [
    {"role": "system", "content": "You will be given an image of breads. Output the number of breads. If you are not sure, just count the number of brown objects you see. Respond with only a number."},
    {"role": "user", "content": "How many breads are in the image?"}
    ]

    formatted_prompt = apply_chat_template(processor, config, messages, num_images=len(image))

    output = generate(model, processor, formatted_prompt, image, verbose=False, temperature=0.0, top_p=0.9)
    # print(output[0])
    return output[0]


# def crop_by_place():
#     img_list = ['./1.jpg','./2.jpg','./3.jpg','./4.jpg','./5.jpg','./6.jpg','./7.jpg','./8.jpg','./9.jpg',]
#     return img_list



def analyze_shelf_image() -> list[str]:
    
    
    # cropped_layers = crop_by_place()

    return generate_output("./temp.jpg")



app = FastAPI()

# Global variable to store the last result
latest_result: Optional[str] = None
from typing import List, Optional
@app.post("/analyze")
async def analyze(images: List[UploadFile] = File(...)):
    global latest_result

    results = []

    for i, image_file in enumerate(images):
        # Read image bytes
        with open("temp.jpg", "wb") as f:
            f.write(await image_file.read())
        temp = Image.open("temp.jpg").convert("RGB")
        # Run inference

        result = analyze_shelf_image()

        results.append(result)

    # Store results globally
    latest_result = results

    return {"results": results}

@app.get("/latest_result")
def get_latest_result():
    if latest_result is None:
        return {"status": "No result available yet"}
    return {"result": latest_result}

from fastapi.responses import FileResponse
import os

@app.get("/last_img")
def get_last_img():
    img_path = "temp.jpg"
    
    if not os.path.exists(img_path):
        return {"status": "No image available yet"}

    return FileResponse(img_path, media_type="image/jpeg")
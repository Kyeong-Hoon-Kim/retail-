from fastapi import FastAPI, UploadFile, File
from rknnlite.api import RKNNLite
from PIL import Image
import numpy as np
import uvicorn
import ctypes
import os

app = FastAPI()

# === RKNN VISION ===
rknn = RKNNLite()
rknn.load_rknn('./qwen2.5_vision_rk3588.rknn')
rknn.init_runtime()

# === RKLLM ===
# Adjust the path to where your compiled RKLLM lib is
RKLLM_LIB_PATH = "./rknn-llm/rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so"

# Load C library
rkllm = ctypes.CDLL(RKLLM_LIB_PATH)

# Example: Define C function signatures (depends on Rockchip docs!)
# These are just placeholders — adjust according to the actual C API
rkllm.llm_init.restype = ctypes.c_int
rkllm.llm_load_model.argtypes = [ctypes.c_char_p]
rkllm.llm_load_model.restype = ctypes.c_int
rkllm.llm_chat_with_vision.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
rkllm.llm_chat_with_vision.restype = ctypes.c_char_p

# Init and load
rkllm.llm_init()
rkllm.llm_load_model(b"./Qwen2.5-VL-3B-Instruct.rkllm")

# === IMAGE UTILS ===
def preprocess_image(image: Image.Image, target_size=(224, 224)):
    image = image.resize(target_size).convert('RGB')
    img_array = np.array(image).astype(np.uint8)
    return img_array

@app.post("/count-items/")
async def count_items(file: UploadFile = File(...)):
    image = Image.open(file.file)
    input_data = preprocess_image(image)

    # Run RKNN inference
    outputs = rknn.inference(inputs=[input_data])
    vision_features = outputs[0].flatten().astype(np.float32)
    vision_length = vision_features.size

    # Create prompt
    prompt = "Count the number of objects in the image.".encode('utf-8')

    # Convert vision_features to ctypes pointer
    vision_ptr = vision_features.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    # Call RKLLM C API
    result = rkllm.llm_chat_with_vision(prompt, vision_ptr, vision_length)

    # Convert result from C string to Python string
    count_result = ctypes.string_at(result).decode('utf-8')

    return {"count_result": count_result}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000)

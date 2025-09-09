import os
import ctypes
import threading
import argparse
from flask import Flask, request, jsonify
import numpy as np
from rknnlite.api import RKNNLite
import cv2
import time

# === Flask App ===
app = Flask(__name__)

# === RKNN Vision Model ===
rknn_lite = RKNNLite()
rknn_model_path = './qwen2.5-vl-7b-vision_rk3588.rknn'
rknn_lite.load_rknn(rknn_model_path)
rknn_lite.init_runtime()

# === RKLLM ===
rkllm_lib = ctypes.CDLL('./librkllmrt.so')

RKLLM_Handle_t = ctypes.c_void_p
userdata = ctypes.c_void_p(None)

class RKLLMResult(ctypes.Structure):
    _fields_ = [("text", ctypes.c_char_p), ("size", ctypes.c_int)]

LLMCallState = ctypes.c_int
LLMCallState.RKLLM_RUN_FINISH = 2

callback_type = ctypes.CFUNCTYPE(None, ctypes.POINTER(RKLLMResult), ctypes.c_void_p, ctypes.c_int)

global_text = []
global_state = -1

def callback_impl(result, userdata, state):
    global global_text, global_state
    if state == LLMCallState.RKLLM_RUN_FINISH:
        global_state = state
    else:
        global_text.append(result.contents.text.decode())

callback = callback_type(callback_impl)

class RKLLMParam(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("max_context_len", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("skip_special_token", ctypes.c_int32),
        ("is_async", ctypes.c_int32),
        ("img_start", ctypes.c_char_p),
        ("img_end", ctypes.c_char_p),
        ("img_content", ctypes.c_char_p),
        ("n_batch", ctypes.c_int32),
        ("extend_param", ctypes.c_uint8 * 116)
    ]

# class RKLLMInput(ctypes.Structure):
#     _fields_ = [("input_type", ctypes.c_int), ("prompt_input", ctypes.c_char_p)]


class RKLLMMultimodalInput(ctypes.Structure):
    _fields_ = [
        ("prompt", ctypes.c_char_p),
        ("image_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_image_tokens", ctypes.c_int),
        ("n_image", ctypes.c_int),
        ("image_height", ctypes.c_int),
        ("image_width", ctypes.c_int),
    ]

# class RKLLMInput(ctypes.Structure):
#     _fields_ = [
#         ("input_type", ctypes.c_int),
#         ("prompt_input", ctypes.c_char_p),  # Used only if input_type == PROMPT
#         ("multimodal_input", RKLLMMultimodalInput),
#     ]
class RKLLMInput(ctypes.Structure):
    _fields_ = [
        ("input_type", ctypes.c_int),
        ("prompt_input", ctypes.c_char_p),
        ("multimodal_input", RKLLMMultimodalInput),
    ]

# Define input_type constants (you should confirm these constants from your rkllm.h or docs)
RKLLM_INPUT_PROMPT = 0
RKLLM_INPUT_MULTIMODAL = 1  # Assuming 1 means multimodal input, check if different

# Adjust ask_llm to accept embeddings and multimodal input:
def ask_llm_multimodal(prompt: str, embedding: np.ndarray):
    global global_text, global_state
    global_text = []
    global_state = -1

    # Prepare embedding pointer
    image_embed = embedding.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    llm_input = RKLLMInput()
    if embedding is None:
        # Text-only mode
        llm_input.input_type = RKLLM_INPUT_PROMPT
        llm_input.prompt_input = ctypes.c_char_p(prompt.encode('utf-8'))
    else:
        # Multimodal mode
        print("\n Multimodal mode with Embedding received!!")
        llm_input.input_type = RKLLM_INPUT_MULTIMODAL
        llm_input.prompt_input = None

        # Fill multimodal_input fields
        llm_input.multimodal_input.prompt = ctypes.c_char_p(prompt.encode('utf-8'))
        llm_input.multimodal_input.image_embed = image_embed
        llm_input.multimodal_input.n_image_tokens = 196  # same as C++ n_image_tokens
        llm_input.multimodal_input.n_image = 1
        llm_input.multimodal_input.image_height = 392
        llm_input.multimodal_input.image_width = 392

    infer_param = RKLLMInferParam()
    infer_param.mode = 0  # GENERATE
    infer_param.lora_params = None
    infer_param.prompt_cache_params = None
    print("\n\nCheckpoint 2.1")
    # rkllm_run(rkllm_handle, ctypes.byref(llm_input), ctypes.byref(infer_param), None)
    ret = rkllm_run(rkllm_handle, ctypes.byref(llm_input), ctypes.byref(infer_param), None)
    print(f"rkllm_run returned: {ret}")
    if ret != 0:
        raise RuntimeError(f"rkllm_run failed with code {ret}")
    print("\n\nCheckpoint 2.2")
    while global_state != LLMCallState.RKLLM_RUN_FINISH:


        pass
    print("\n\nCheckpoint 2.3")
    print("\nGB text: ", global_text)
    return ''.join(global_text)

class RKLLMInferParam(ctypes.Structure):
    _fields_ = [("mode", ctypes.c_int), ("lora_params", ctypes.c_void_p), ("prompt_cache_params", ctypes.c_void_p)]

rkllm_handle = RKLLM_Handle_t()
rkllm_init = rkllm_lib.rkllm_init
rkllm_init.argtypes = [ctypes.POINTER(RKLLM_Handle_t), ctypes.POINTER(RKLLMParam), callback_type]
rkllm_init.restype = ctypes.c_int

print("\n\n Checkpoint 1.1")
# Init RKLLM model
rkllm_model_path = b'./Qwen2.5-7B.rkllm' 
param = RKLLMParam()

print("\n\n Checkpoint 1.2")
param.model_path = rkllm_model_path
param.max_context_len = 4096
param.max_new_tokens = 128
param.top_k = 1
# param.top_p = 0.9
param.temperature = 0.5
# param.repeat_penalty = 1.1
# param.frequency_penalty = 0.0
# param.presence_penalty = 0.0
# param.mirostat = 0
# param.mirostat_tau = 5.0
# param.mirostat_eta = 0.1
param.skip_special_token = 1
param.n_batch = 1
# param.is_async = 1
param.extend_param = (ctypes.c_uint8 * 116)()
param.extend_param[0] = 1               # enable extended config
param.extend_param[1] = 0x08            # NPU + CPU execution
# param.extend_param[2] = 0xFF            # CPU mask (enable cores 0–7)
# param.extend_param[3] = 8               # Number of CPUs to use

param.img_start = b"<|vision_start|>"
param.img_end = b"<|vision_end|>"
param.img_content = b"<|image_pad|>"

# rkllm_init(ctypes.byref(rkllm_handle), ctypes.byref(param), callback)
import os
# available_cpus = os.sched_getaffinity(0)
# print(f"Detected CPUs: {available_cpus}")
# os.sched_setaffinity(0, available_cpus)
# os.sched_setaffinity(0, {0, 1, 2, 3})

ret = rkllm_init(ctypes.byref(rkllm_handle), ctypes.byref(param), callback)
print("Init returned:", ret)
if ret != 0:
    raise RuntimeError(f"rkllm_init failed with code {ret}")
print("\n\n Checkpoint 1.3")
rkllm_run = rkllm_lib.rkllm_run
print("\n\n Checkpoint 1.4")
rkllm_run.argtypes = [RKLLM_Handle_t, ctypes.POINTER(RKLLMInput), ctypes.POINTER(RKLLMInferParam), ctypes.c_void_p]
print("\n\n Checkpoint 1.5")
rkllm_run.restype = ctypes.c_int

# === Helpers ===
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img, (392, 392))
    return np.expand_dims(resized, axis=0).astype(np.uint8)

def get_image_embedding(image_path):
    img = preprocess_image(image_path)
    outputs = rknn_lite.inference(inputs=[img])
    # print("THE SHAPE::: ", outputs.shape)
    return outputs[0].flatten().astype(np.float32)

def ask_llm(prompt):
    global global_text, global_state
    global_text = []
    global_state = -1
    llm_input = RKLLMInput()
    llm_input.input_type = 0  # PROMPT
    llm_input.prompt_input = ctypes.c_char_p(prompt.encode('utf-8'))
    infer_param = RKLLMInferParam()
    infer_param.mode = 0  # GENERATE
    infer_param.lora_params = None
    infer_param.prompt_cache_params = None
    rkllm_run(rkllm_handle, ctypes.byref(llm_input), ctypes.byref(infer_param), None)
    while global_state != LLMCallState.RKLLM_RUN_FINISH:
        pass
    return ''.join(global_text)

# === Flask Route ===

@app.route('/count', methods=['POST'])
def count_items():
    print(">>> /count route triggered")
    print("Headers:", request.headers)
    try:
        data = request.get_json(force=True)
    except Exception as e:
        print("Failed to parse JSON:", e)
        return jsonify({"error": "Invalid JSON"}), 400
    print("Received JSON data:", data)

    image_path = data.get('image_path') if data else None
    

    embed = get_image_embedding(image_path)
    print("\n embedding: ", embed)
    prompt = f"Count the number of items in this image."
    # prompt = "what is your name?"
    response = ask_llm_multimodal(prompt, embed)
    # response = ask_llm(prompt)
    print("\n response: ", response)
    return jsonify({"count_result": response.strip()})


@app.route('/ping', methods=['GET'])
def ping():
    print("Ping received")
    return "pong"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)

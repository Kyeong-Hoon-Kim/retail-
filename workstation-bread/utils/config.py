import sys
import os

# 상위 디렉토리를 모듈 경로에 추가
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from prompts import *

# 여러 모델들
model_path = "../../hoon/llm/Qwen-VL/models/qwen2.5-vl-7b-instruct"

# model_path = "../../hoon/llm/Qwen-VL/models/qwen2-vl-2b-instruct"
# model_path = "Qwen/Qwen2.5-14B-Instruct"
# model_path = "../hoon/llm/Qwen-VL/models/Qwen2.5-VL-72B-Instruct"
# model_path = "/workspace/llm/rknn-llm/examples/Qwen2-VL-2B_Demo/models/Qwen2.5-VL-72B-Instruct"


# 실험 데이터셋 설정
# exp_type = "case1_easy"
# exp_type = "case1_hard"
# exp_type = "case2"
# exp_type = "case1"
# exp_type = "case4"
exp_type = "case_3_by_3"

# 전처리 종류
set_preprocess_type ="crop_by_layer" #"cropped" #"base" #

prompt_name = "single_layer"
prompt = ""

if prompt_name == "base":
    prompt = SYSTEM_PROMPT
if prompt_name == "CoT":
    prompt = COT_PROMPT
if prompt_name == "reflect":
    prompt = REFLECT_PROMPT
if prompt_name == "reflect_2":
    prompt = REFLECT_PROMPT_2
if prompt_name == "single_layer":
    prompt = SINGLE_PROMPT


set_analysis_true = False
if exp_type != "case1_hard" and exp_type != "case1_easy":
    set_analysis_true = True
analysis_prompt = ANALYZE_PROMPT

interpret_prompt = INTERPRET_PROMPT

prompt2 = SINGLE_2_PROMPT
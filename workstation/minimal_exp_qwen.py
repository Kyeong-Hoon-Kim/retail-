import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
from utils.crop_img import crop_img, crop_by_layer
from utils import config
import glob
import os
import re

def resize_with_aspect_ratio(img, max_size=540):
    w, h = img.size
    if max(w, h) <= max_size:
        return img
    scale = max_size / max(w, h)
    new_size = (int(w * scale), int(h * scale))
    return img.resize(new_size, Image.BICUBIC)

def get_item_total(filename):
    base = os.path.basename(filename)
    nums = list(map(int, base.replace(".jpg", "").split("_")))
    return sum(nums)

def sort_paths_by_modulo_group(image_paths, modulo=5):
    # Create buckets for each remainder group
    groups = {i: [] for i in range(modulo)}
    
    for path in image_paths:
        total = get_item_total(path)
        groups[total % modulo].append((total, path))
    
    # Sort each group by total sum
    for key in groups:
        groups[key].sort()

    # Concatenate in order: group 0, then 1, 2, ..., modulo-1
    sorted_paths = []
    for i in range(modulo):
        sorted_paths.extend([path for _, path in groups[i]])

    return sorted_paths


def load_images(exp_type):
    if config.exp_type == "case1_easy":
        image_paths = glob.glob("../imgs/minimal_exp_imgs/case1_easy/*.jpg")
    elif config.exp_type == "case1_hard":
        image_paths = glob.glob("../imgs/minimal_exp_imgs/case1_hard/*.jpg")
    else:
        name = config.exp_type
        modulo = int(name[-1])
        all_paths = glob.glob("../imgs/minimal_exp_imgs/*/*.jpg")
        image_paths = sort_paths_by_modulo_group(all_paths, modulo=modulo)    
    images = []
    labels = []

    for path in image_paths:
        try:
            img = Image.open(path).convert("RGB")
            img = resize_with_aspect_ratio(img)
            # img.save("./resize_img.jpg")
            images.append(img)

            filename = os.path.basename(path)  # e.g., "1_2_0_0.jpg"
            name_without_ext = os.path.splitext(filename)[0]  # "1_2_0_0"
            label = list(map(int, name_without_ext.split("_")))  # [1, 2, 0, 0]
            labels.append(label)

        except Exception as e:
            print(f"!!!! Skipping image {path} due to error: {e}")

    return images, labels

def generate_output(img):
    # 메시지 구성
    curr_prompt = config.prompt
    messages = [
        {"role": "system", "content": curr_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},     
            ]
        }
    ]

    # 입력 변환
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to("cuda" if torch.cuda.is_available() else "cpu")

    # 생성
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
            repetition_penalty=1.1
        )
        # generated_ids = model.generate(**inputs, max_new_tokens=4028)

    # 후처리
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return output_text



# text만 넣고 다시 질문
def self_reflect_output(model, processor, output_text, device="cuda"):
    if not output_text or not output_text.strip():
        return "[WARNING] No initial output to reflect on."

    first_output = output_text.strip()

    reflection_prompt = f"""
        다음은 모델이 생성한 이미지에 대한 분석입니다.

        {first_output}

        해당 분석을 바탕으로, 각 선반에 **물건 종류 상관 없이** 몇개의 물건이 있는지 숫자를 세어주세요.
        - 모든 층이 포함되었는지 확인해주세요.
        - 층 순서가 올바른지 확인해주세요. (위에서부터 1층, 2층, 3층,...)
        - 개수 형식은 '숫자층: 숫자개' 형태로 유지해주세요.
        - 설명 없이 결과만 출력해주세요.

        예시 형식:
        - 1층: 2개
        - 2층: 0개
        - 3층: 3개
        """

    reflection_messages = [
        {"role": "system", "content": reflection_prompt},
        {"role": "user", "content": "위 결과를 검토하고 필요한 경우 수정해 주세요."}
    ]

    # Prepare input for second round (text-only)
    reflection_text = processor.apply_chat_template(reflection_messages, tokenize=False, add_generation_prompt=True)
    reflection_inputs = processor(
        text=[reflection_text],
        images=None,
        videos=None,
        padding=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        reflection_ids = model.generate(
            **reflection_inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.2,
            top_p=0.9
        )

    reflection_output = processor.batch_decode(
        reflection_ids[:, reflection_inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    return reflection_output.strip()



def analyze_output(model, processor, prev_data, curr_data, device="cuda"):
    if not prev_data or not curr_data:
        return "[WARNING] No data to reflect on."

    # prev_output = prev_data.strip()


    analysis_messages = [
        {"role": "system", "content": config.analysis_prompt},
        {"role": "user", "content": f"5분전 데이터:\n {prev_data} \n 현재 데이터:\n {curr_data}"}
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



if __name__ == "__main__":

    # 모델 및 프로세서 로드
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.model_path,
        torch_dtype="auto",
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(
        config.model_path
    )

    images, labels = load_images(config.exp_type)



    # 저장 폴더
    result_path = f"../results/{config.set_preprocess_type}_{config.prompt_name}/{config.exp_type}_results.txt"
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    result_file = open(result_path, "w", encoding="utf-8")

    predictions = []
    curr_pred = []

    # 이전과 현재 매대 사진 결과 데이터
    prev = None
    curr = ""
    # pp = 0
    for i in range(len(images)):
        log_lines = []

        log_lines.append(f"\n==================== 이미지 ID {i+1} ====================")
        img = images[i]
        
        # 전처리 실행 한 경우
        if config.set_preprocess_type == "cropped":
            img = crop_img(img)
        if config.set_preprocess_type == "crop_by_layer":
            cropped_imgs = crop_by_layer(img)

        # inference
        gt = labels[i]
        output_text = ''
        
        if config.set_preprocess_type == "crop_by_layer":
            log_lines.append("\n========== 모델 출력 ==========")
            floor = 1
            curr_pred = []
            for layer_img in cropped_imgs:
                output_text = generate_output(layer_img)
                curr += f"- {floor} 층: {output_text[0].strip()} 개\n"
                log_lines.append(f"- {floor} 층: {output_text[0].strip()} 개")
                floor += 1
                # curr_pred.append(int(output_text[0].strip()))
                # layer_img.save(f"../results/{config.set_preprocess_type}_{config.prompt_name}/{pp}.png")
                # pp += 1
            if config.set_analysis_true:
                if not prev:
                    prev = curr
                    
                elif prev:
                    analysis_output = analyze_output(model, processor, prev, curr)
                    log_lines.append("\n========== 매대 분석 ==========")
                    # log_lines.append("\n==== 이전 ====")
                    # log_lines.append(prev)
                    # log_lines.append("\n==== 현재 ====")
                    # log_lines.append(curr)
                    log_lines.append(analysis_output)
                    for line in analysis_output.split("\n"):
                        match = re.search(r"\d+\s*층:\s*(동일|증가|감소)", line)
                        if match:
                            curr_pred.append(match.group(1))
                    prev = curr
                curr = ""
                log_lines.append("")

            


        if config.set_preprocess_type != "crop_by_layer":
            output_text = generate_output(img)
        
            log_lines.append("\n========== 모델 출력 ==========")

            log_lines.append(output_text[0].strip())
            
            if config.prompt_name == "reflect":
                if output_text and output_text[0].strip():
                    # log_lines.append(output_text[0])
                    revised_output = self_reflect_output(model, processor, output_text[0])
                    log_lines.append("\n========== 모델 자기 검토 결과 ==========")
                    log_lines.append(revised_output)
                output_text = revised_output

            # 추론 결과 array형태로도 저장
            for lo in output_text[0].split("\n"):
                match = re.match(r"-\s*(\d+)\s*층[:\-]?\s*(\d+)\s*개", lo)
                if match:
                    # floor = int(match.group(1))
                    count = int(match.group(2))
                    curr_pred.append(count)
            
        # else:
        #     log_lines.append("[WARNING] 모델이 아무것도 생성하지 않았습니다.")

        log_lines.append("========== 실제 갯수 ==========")
        for j in range(len(gt)):
            log_lines.append(f"- {j+1} 층: {gt[j]} 개")
        log_lines.append("")

        predictions.append(curr_pred)
        curr_pred = []
        # Print and write
        for line in log_lines:
            print(line)
            result_file.write(line + "\n")
        
    result_file.write("Array Pred: " + str(predictions) + "\n")
    if not config.set_analysis_true:
        result_file.write("Ground Truth: " + str(labels))
    else:
        gt_comparison = [[]]  # First is empty (no previous data)
        for j in range(1, len(labels)):
            prev = labels[j - 1]
            curr = labels[j]
            result = []
            for p, c in zip(prev, curr):
                if c > p:
                    result.append("증가")
                elif c < p:
                    result.append("감소")
                else:
                    result.append("동일")
            gt_comparison.append(result)
        result_file.write("Ground Truth: " + str(gt_comparison))
        
    print(f"\n 결과 데이터 {result_path}에 저장 완료")

    result_file.close()


## File Informations
- demo: vision rknn 및 language rkllm을 모두 사용하는 데모 파일
- imgenc: vision rknn으로 이미지를 벡터로 변환하는 데모 파일
- llm: language rkllm만을 사용하여 llm과 대화하는 데모 파일

*사용 방법은 공식 airockchip의 rknn-llm 리포에 README 참조*

## Requirements
```
rkllm-toolkit==1.2.0
rknn-toolkit2==2.2.1
python==3.8
```
혹은 `pip install -r requirements_rkllm.txt` 실행


## RKLLM Conversion

*기본적으로는 rknn-llm 리포 참조*

VLM의 rknn변환은 두가지 크게 두가지 단계로 나뉩니다.
1. VLM의 ViT부분의 rknn 변환 (vision rknn 생성)
2. VLM의 LLM부분의 rkllm 변환 (language rkllm 생성)

vision rknn은 이미지를 언어모델에 주기전에 벡터 변환해주는 역할을 합니다.
language rkllm은 락칩 구동용 언어모델입니다.

### Vision rknn 변환

```bash
# First time to generate cu_seqlens and rotary_pos_emb, need to set 'step' to 1
python export/export_vision.py --step 1 --path /path/to/Qwen2.5-VL-model --batch 1 --height 392 --width 392
# Second time to export onnx model, need to set 'step' to any number except 1
python export/export_vision.py --step 0 --path /path/to/Qwen.5-VL-model --savepath /path/to/save/qwen2-vl-vision.onnx --batch 1 --height 392 --width 392
```

```bash
python export/export_vision_rknn.py --path /path/to/save/qwen2.5-vl-vision.onnx --target-platform rk3588
```

### RKLLM 변환
Vision 변환과 달리 LLM 변환의 경우, custom input embedding 코드를 작성하였습니다.

    1. 매대분석 실험에 사용하였던 데이터셋 이미지를 활용하여 datasets.json을 생성
    2. make_input_embeds_for_quantization.py 대신 custom py 파일 사용하여
```bash
python data/make_custom_input_embeds_7B.py --path /path/to/Qwen2.5-VL-model
```
    실행 후 inputs_smallest.json 생성
    3. export_rkllm.py로 rkllm 변환

새로운 데이터셋이 준비된다면, datasets.json 파일과 동일한 format으로 새로운 이미지를 부르는 json파일을 생성하면 됩니다.


## Notes
- demo, imgenc, llm 생성을 위해 build-linux.sh를 사용하기 전, deploy/src/main.cpp 에서 image_embed_len 및 이미지 사이즈가 맞는지 체크 필요합니다
- 비전 파트 onnx 변환시, Qwen2.5-VL-7B의 경우, opset=14로 진행하여야 오류가 없습니다. (3B모델은 opset=18)
    - 해당 이슈의 원인은 파악하지 못했으며, 최신 버전의 rkllm에선 문제가 없을수도 있습니다
- 현 코드는 7B모델 변환용으로, 3B모델을 바로 변환하려 할 시 락칩에서 rknn과 rkllm이 올바르게 작동하지 않을 가능성이 큽니다.



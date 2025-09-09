## Folder Informations
- edge_side_codes: 카메라 연결 후 욜로 모델로 사람 탐지 및 영역 지정 등의 코드들입니다
- workstation: 워크스테이션에서 qwen 모델 호스팅 후 엣지쪽 코드로 이미지들 추론 결과 반환합니다. 또한, 실험용 코드들도 포함되어있습니다.
- workstation-bread: workstation 디렉토리와 동일합니다. single_prompt만 retail 물건 카운트에서 빵 갯수 카운트로 바뀌었을뿐입니다.
- rkllm: rkllm변환용 코드 및 생성된 예시 데모 파일들입니다.
- mlx_codes: mlx에서 qwen모델 호스팅용 코드 및 데모 app, 그리고 LoRa finetuning코드들이 있습니다.
- yolo_mask

## Notes
- Sample finetuned models and yolo_mask_classification models are saved in Google Drive
- Sample mlx-converted Qwen2.5-VL models can be found in the huggingface mlx-community
- rknn, workstation, mlx중 모델을 호스팅할 환경에 따라 세팅을 한 후, edge_side_codes들로 이미지 전송 및 사람 탐지 등의 작업을 수행하면 됩니다

## Environment Installation & Setup

run `pip install -r requirements_<name>.txt` to install dependencies


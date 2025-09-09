## File Informations
1. experiments에서는 시도해보았던 gaussian / laplacian / denoise / 등등의 실험용 코드들입니다
2. mlx-vlm repo 사용하여 LoRa 튜닝 가능
3. Qwen2.5-3B, 7B vision rknn 및 rkllm은 드라이브에 있습니다
4. app은 fast api로 mlx qwen 호스팅 후 yolo_vid_fast.py로 이미지를 모두 보내도록하는 데모용 파일입니다

### 데모 app 실행
requirements_mlx.txt 설치 후, 터미널에서 `chmod +x app` 입력

그 후, `./app` 혹은 app파일 더블 클릭 시 shell 파일에 저장된 커맨드들이 yolo코드와 qwen호스팅 코드를 실행시킵니다

*edge_side_codes의 파일 필요 (app shell file내 파일 디렉토리 위치 확인)*



## mlx Library 사용 주의 사항
mlx의 경우 LoRa 튜닝 시도 시 mlx-vlm 라이브러리를 클론하여 사용
mlx 라이브러리에 버그가 많기에 버전에 따라서는 현재 고쳐졌을수도 있지만 제가 겪어야했던 주요 수정 사항으로는:
1. models/model name/language.py 의 language model class에서 rope_deltas가 제대로 초기화 되지 않는 이슈가 있었습니다. __call__ 메소드에서 rope_deltas를 local variable로 활용하도록 고치고 사용하면 해결됩니다
2. audio 데이터가 없는 영상의 경우, 읽으려고 시도하지 않아야함에도 리포에서는 기본값으로 무조건 음성 데이터가 있다고 가정되어 있었습니다
3. trainer.py의 input_id와 attn_mask shape또한 사용하는 모델에 따라 직접 고쳐줘야합니다

### Additional Notes
- lora.py, trainer/utils.py에서 아래 listOfModules에서 기본값은 language_model layer만 찾아서 업데이트합니다 -> ViT파트 함께 추가 학습하고자한다면 vision tower모듈을 추가해주면 됩니다
- 저희가 가진 맥미니 디바이스에선 Qwen2.5-7B 8bit 모델까진 구동 가능하지만 fp16부터는 OOM이 뜹니다
- rk3588 대비 추론 속도 / 정확도 / 개발 편의성이 조금 앞섭니다
- Robust하지 않은, occlusion 거의 없는, 이미지 사이즈 (396 이상)와 배경 색 대비 (조명 영향) 까지 적절한 환경에 한해서 갯수 추론 최대 98% 정확도 (7B MLX)
- 아래 실험 plot에서 볼 수 있듯이 laplacian 필터를 통한 이미지 전처리가 가장 유의미한 성능 향상을 보였습니다. 
![mlx_screenshot](../screenshots/mlx_screenshot.png)
향후 laplacian뿐만 아닌 타 이미지 향상 기법, 혹은 light-weight SR 모델을 이미지 전처리에 사용할 수 있다면 성능 향상에 크게 도움이 될것으로 생각됩니다.


### Used Data
USB-Camera로 6층 데모룸 주황색 매대 정면 촬영 (실 환경과 달리 변수 없이 통제된 환경) 후 약 225장 이미지 준비

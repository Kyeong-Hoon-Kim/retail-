## File Informations
1. models/model_registry.py 에서 호스팅 할 모델 선택 가능
2. models/qwen_vl_wrapper.py 에서 추론 함수 정의
3. prompts/ 디렉토리에는 여러 prompt들이 있지만 데모에선 추론 시간 및 간소화를 위해 single_prompt.py만 사용 (cot / reflect / interpret prompt등은 실험용)
4. uvicorn api_inference:app 을 통해 모델 호스팅 가능 (analyze API는 이미지를 리스트로 받기에 몇장을 한번에 보내던 순서대로 처리)
5. train_data.jsonl을 준비 후, finetune_3B.py로 LoRa finetuning 가능
6. edge_side_codes/ 서버측이 아닌 엣지측에서 욜로로 탐지 후 모델에게 추론을 요청하는 코드들
7. 구글 드라이브에 qwen2.5-vl-3b-lora (sample_for_workstation)으로 예시 distilled 된 모델 있습니다. (초기 매대분석시 훈련시킨 모델, 실험용이었기에 향후 더 다양하고 여러 각도에서 찍은 데이터로 새로 훈련 시키는것을 권장합니다)


### Notes
- 실험용으로 사용하였던 코드 및 프롬프트들고 남겼습니다
- 이미지 파일은 디렉토리에 포함시키지 않았지만 주로 6층 데모룸 매대를 찍었기에 RTSP카메라 등을 통해 재현 가능합니다


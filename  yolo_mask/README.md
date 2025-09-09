# File Informations
1. performance_analysis.py - pt yolo 파일 성능 체크용
2. performance_rockchip.py - rknn 파일 락칩에서의 성능 체크용

# 모델 생성 및 훈련 방법
1. Kaggle Face Mask Dataset 기본으로 yolov8, 11, 12 및 mobilenet v2 훈련 (https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)
2. 클래스 불균형 및 데이터의 다양성 부족으로 실제 사용시 성능 이슈 발견
3. 타 dataset들 다운로드 (including photoshopped data) 후, Kaggle Face Mask Dataset와 비슷한 규격이 되도록 process
3-1. face detection 욜로 모델을 통해 새로운 데이터들에서 얼굴만 추출
3-2. "마스크 부적절 착용" 클래스를 사용 안하고 "착용" 및 "미착용"으로 한정 후 데이터 갯수도 1:1 비율로 정리
3-3. 해당 새로운 데이터셋으로 학습 후 결과 양호
4. 위 과정으로 훈련 시킨 모델들은 drive에 있습니다 (yolov8 및 mobilenet)



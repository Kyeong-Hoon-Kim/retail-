import cv2
from ultralytics import YOLO
import numpy as np
import requests
import threading
import time
import json


RTSP_URL = "rtsp://admin:Dreamhunt1!@192.168.2.200:554/profile2/media.smp"
MODEL_URL = "http://0.0.0.0:8051/analyze"
WIDTH, HEIGHT = 1280,720


# 10s걸리는 7B 모델을 디폴트값으로 현재 설정해둔 상태 (10초 7B 모델이 그나마 안정적, 3B모델은 환경이 매우 좋을 경우 사용 가능)
# 환경이 안좋아 성능이 안좋을 경우, 10s_model로 변경시, 14~16s걸리는 7B모델 사용 권장
# 반대로 성능이 충분히 좋은 환경인것 같다면 host_qwen_model.py로 가서 3B모델로 바꾸면 더 빠른 모델 사용 가능 (6~7초)
set_model_quality = "10s_model"


if set_model_quality == "10s_model": # 7s for 3b 
    img_size = 196
if set_model_quality == "15s_model": # 10s for 3b
    img_size = 256
if set_model_quality == "30s_model": # 15s for 3b
    img_size = 396


latest_frame = None
running = True

def reader():
    global latest_frame, running

    while running:
        cap = cv2.VideoCapture(RTSP_URL)
        if not cap.isOpened():
            print("Cannot open RTSP, retrying in 2s")
            time.sleep(2)
            continue
        print("RTSP Stream Opened")

        while running:
            ret, frame = cap.read()
            if not ret:
                print("Frame grab failed, reconnecting....")
                break
            
            frame = cv2.resize(frame, (WIDTH,HEIGHT))
            latest_frame = frame

        cap.release()
        print("Reconnecting to RTSP...")

threading.Thread(target=reader, daemon=True).start()


def send_to_gpu(images):
    files = []
    for i, img in enumerate(images):
        resized = cv2.resize(img, (img_size, img_size))
        _, buffer = cv2.imencode('.jpg', resized)
        files.append(('images', (f'image_{i}.jpg', buffer.tobytes(), 'image/jpeg')))

    try:
        res = requests.post(MODEL_URL, files=files)
        # print("Status code:", res.status_code)
        # if res.status_code == 200:
            # print("Server response:", res.json())
        # else:
            # print("Error:", res.text)
    except Exception as e:
        print("Request failed:", e)
    return res.json()['results'][0]


def draw_grid_on_roi(frame, roi_coord, num_layer=3, num_cols=3):
    x1, x2, y1, y2 = roi_coord
    roi_width = x2 - x1
    roi_height = y2 - y1

    vertical_lines = [int(x1 + roi_width * i / num_cols) for i in range(num_cols + 1)]
    horizontal_lines = [int(y1 + roi_height * i / num_layer) for i in range(num_layer + 1)]

    for x in vertical_lines:
        cv2.line(frame, (x, y1), (x, y2), (255, 0, 0), 1)

    for y in horizontal_lines:
        cv2.line(frame, (x1, y), (x2, y), (255, 0, 0), 1)

def to_gray(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return gray


def draw_rectangle(event, x, y, flags, param):
    global roi_rect, temp_frame
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_rect = [(x, y)]
    elif event == cv2.EVENT_LBUTTONUP:
        roi_rect.append((x, y))
        cv2.rectangle(temp_frame, roi_rect[0], roi_rect[1], (0, 255, 255), 2)
        cv2.imshow("Select ROI", temp_frame)


def save_results(results, timestamps=None):

    with open("latest_result.json", "w") as f:
        json.dump(results, f)
    
    with open("latest_timestamp.json", "w") as f:
        json.dump(timestamps, f)

if __name__=="__main__":
    # Load model
    model = YOLO("yolov8n.pt")

    # Open video and grab first frame
    # url = (
    #     "rtsp://admin:Dreamhunt1!@192.168.2.200:554/profile2/media.smp"
    # )
    # cap = cv2.VideoCapture("rtsp://admin:Dreamhunt1!@192.168.2.200:554/profile2/media.smp")
    
    # cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    # cap = cv2.VideoCapture(0)
    print("Waiting for first frame...")
    while latest_frame is None:
        time.sleep(0.1)
    first_frame = latest_frame.copy()
    roi_rect = []
    temp_frame = first_frame.copy()
    

    cv2.namedWindow("Select ROI")
    cv2.setMouseCallback("Select ROI", draw_rectangle)

    print("Drag to select ROI, then press any key to continue...")
    while True:
        cv2.imshow("Select ROI", temp_frame)
        if cv2.waitKey(1) & 0xFF != 255:
            break

    cv2.destroyWindow("Select ROI")

    # Convert selected rectangle into polygon (as expected by pointPolygonTest)
    if len(roi_rect) != 2:
        print("ROI selection failed.")
        exit()

    (x1, y1), (x2, y2) = roi_rect
    roi = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])  # Rect as polygon
    roi_coord = [x1, x2, y1, y2]
    # Save initial ROI image
    roi_crop = first_frame[y1:y2, x1:x2]
    # roi_crop = to_gray(roi_crop)

    cv2.imwrite("usb_roi_initial_4.jpg", roi_crop)
    print("Saved initial ROI image as usb_roi_initial_4.jpg")

    height, width = roi_crop.shape[:2]

    crop_w = width // 3
    crop_h = height // 3
    curr_num = 1
    images= []
    res_per_roi = [0] * 9
    for i in range(3):         # vertical slices
        for j in range(3):     # horizontal slices
            left = j * crop_w
            upper = i * crop_h
            right = left + crop_w if j < 2 else width
            lower = upper + crop_h if i < 2 else height

            cropped = roi_crop[upper:lower, left:right]

            # cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            cropped = cv2.resize(cropped, (img_size,img_size))
            gray_img = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
            gray_img = cv2.resize(gray_img, (img_size, img_size))
            laplacian = cv2.Laplacian(gray_img, cv2.CV_64F)
            laplacian = cv2.convertScaleAbs(laplacian)
            laplacian_color = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2RGB)
            sharpened = cv2.addWeighted(cropped, 1.0, laplacian_color, 1.0, 0)
            # sharpened = cv2.resize(sharpened, (img_size, img_size))
            # sharpened = to_gray(sharpened)
            cv2.imwrite(f"{curr_num}.jpg", sharpened)
            images.append(sharpened)
            res = send_to_gpu(images)
            res_per_roi[j*3 + i] = res
            save_results(res_per_roi)
            images= []
            curr_num += 1
    curr_num = 1

    # send_to_gpu()
   


    human_inside_roi = False # 이전에 사람이 있었는지
    images = []

    # Detection loop
    while running:
        if latest_frame is None:
            continue
        frame = latest_frame.copy()
        results = model(frame, verbose=False)[0]
        

        # ROI
        cv2.polylines(frame, [roi], isClosed=True, color=(0, 255, 255), thickness=2)


        # Draw 3x3 grid lines over ROI
        draw_grid_on_roi(frame, roi_coord, num_layer=3)
        current_inside = 0  # Tracks whether any person is inside this frame

        for box in results.boxes:
            cls = int(box.cls[0])
            if cls != 0:
                continue  # Only detect 'person'

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            # Compute IoU with ROI
            rx1, ry1 = np.min(roi, axis=0)
            rx2, ry2 = np.max(roi, axis=0)

            ix1 = max(x1, rx1)
            iy1 = max(y1, ry1)
            ix2 = min(x2, rx2)
            iy2 = min(y2, ry2)

            iw = max(ix2 - ix1, 0)
            ih = max(iy2 - iy1, 0)
            intersection = iw * ih

            area_person = (x2 - x1) * (y2 - y1)
            area_roi = (rx2 - rx1) * (ry2 - ry1)
            union = area_person + area_roi - intersection
            iou = intersection / union if union != 0 else 0

            # Mark presence if IoU exceeds threshold
            if iou > 0.01:
                current_inside += 1
                cv2.putText(frame, "ALERT!", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            
        # Handle state change
        if current_inside > 0 and not human_inside_roi:
            print("[ALERT] Human ENTERED the zone!")
        elif current_inside == 0 and human_inside_roi:
            print("[ALERT] Human EXITED the zone!")
            start_time=time.time()
            exit_roi_crop = latest_frame[roi_coord[2]:roi_coord[3], roi_coord[0]:roi_coord[1]]
            # exit_roi_crop = to_gray(exit_roi_crop)

            # API로 추론 시작

            ########################## added 9 image save code ##############
            crop_w = width // 3
            crop_h = height // 3
            curr_num = 1
            for i in range(3):         # vertical slices
                for j in range(3):     # horizontal slices
                    left = j * crop_w
                    upper = i * crop_h
                    right = left + crop_w if j < 2 else width    # handle last column
                    lower = upper + crop_h if i < 2 else height  # handle last row

                    cropped = exit_roi_crop[upper:lower, left:right]

                    # cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
                    cropped = cv2.resize(cropped, (img_size,img_size))
                    gray_img = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
                    gray_img = cv2.resize(gray_img, (img_size, img_size))
                    laplacian = cv2.Laplacian(gray_img, cv2.CV_64F)
                    laplacian = cv2.convertScaleAbs(laplacian)
                    laplacian_color = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2RGB)
                    sharpened = cv2.addWeighted(cropped, 1.0, laplacian_color, 1.0, 0)
                    # sharpened = cv2.resize(sharpened, (98, 98))
                    # sharpened = to_gray(sharpened)
                    # cv2.imwrite(f"{curr_num}.jpg", sharpened)
                    images.append(sharpened)
                    
                    curr_num += 1
            curr_num = 1
            ###############################################################
            res = send_to_gpu(images)
            res_per_roi[j*3 + i] = res
            save_results(res_per_roi)
            images = []

            # update initial
            
            print("Time passed since human left: ", time.time() - start_time)
        # Update state
        # if cv2.waitKey(1) & 0xFF != 255:
            # send_to_gpu()
        human_inside_roi = current_inside

        # Show frame
        cv2.imshow("Frame", frame)#dkj
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
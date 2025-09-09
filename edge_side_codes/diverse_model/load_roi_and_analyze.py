import cv2
import numpy as np
import requests
import threading
import time
import json
import os
from ultralytics import YOLO

# ------------------ Config ------------------
MODEL_URL = "http://127.0.0.1:8000/analyze"
WIDTH, HEIGHT = 1280, 720
img_size = 396  

latest_frame = None
running = True
camera_index = 0   # 기본 0으로 시작
camera_index_list = [0,1]
cap = None
# -------------------------------------------
def load_roi_preset(index):
    preset_map = {
        0: "saved_roi_data/roi_preset_1.json",
        1: "saved_roi_data/roi_preset_2.json",
    }
    path = preset_map.get(index)
    if not os.path.exists(path):
        raise FileNotFoundError(f"ROI preset file not found: {path}")
    with open(path, "r") as f:
        data = json.load(f)

    orig_w, orig_h = data["frame_size"]
    items = data["items"]

    # Rescale normalized coords to match resized WIDTH × HEIGHT
    region_polygons = []
    for name, pts in items.items():
        abs_pts = [(int(x * WIDTH), int(y * HEIGHT)) for (x, y) in pts]
        region_polygons.append(np.array(abs_pts))

    return region_polygons

region_polygons = load_roi_preset(camera_index)


def reader():
    global latest_frame, running, cap

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Cannot open camera {camera_index}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = 1.0 / fps if fps > 0 else 1/30

    while running:
        ret, frame = cap.read()
        if not ret:
            break
        latest_frame = cv2.resize(frame, (WIDTH, HEIGHT))
        time.sleep(delay)
    cap.release()

def switch_camera(new_index):
    global camera_index, cap, latest_frame, region_polygons
    print(f"Switching to camera {new_index}")
    camera_index = new_index
    if cap is not None:
        cap.release()
    # restart reader
    threading.Thread(target=reader, daemon=True).start()
    region_polygons = load_roi_preset(camera_index)

def polygon_to_bbox(polygon):
    x_min = min([p[0] for p in polygon])
    y_min = min([p[1] for p in polygon])
    x_max = max([p[0] for p in polygon])
    y_max = max([p[1] for p in polygon])
    return x_min, y_min, x_max, y_max

def iou_bbox_roi(bbox, roi_poly):
    x1, y1, x2, y2 = bbox
    rx1, ry1, rx2, ry2 = polygon_to_bbox(roi_poly)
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
    return intersection / union if union != 0 else 0

def send_to_gpu(images):
    files = []
    for i, img in enumerate(images):
        resized = cv2.resize(img, (img_size, img_size))
        _, buffer = cv2.imencode('.jpg', resized)
        files.append(('images', (f'image_{i}.jpg', buffer.tobytes(), 'image/jpeg')))
    try:
        res = requests.post(MODEL_URL, files=files)
    except Exception as e:
        print("Request failed:", e)
        return None
    return res.json()['results'][0]

def save_results(results):
    with open("latest_result.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    threading.Thread(target=reader, daemon=True).start()

    print("Waiting for first camera frame...")
    while latest_frame is None:
        time.sleep(0.1)

    human_inside = [False] * len(region_polygons)
    res_per_roi = [0] * len(region_polygons)
    save_results(res_per_roi)

    print("Starting detection loop...")
    while running:
        if latest_frame is None:
            continue
        frame = latest_frame.copy()

        # Draw ROI overlays
        overlay = frame.copy()
        for poly in region_polygons:
            cv2.polylines(frame, [poly], True, (0, 255, 255), 2)
            cv2.fillPoly(overlay, [poly], (0, 255, 255))
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.75, 0)

        results = model(frame, conf=0.7, verbose=False)[0]
        current_inside_counts = [0] * len(region_polygons)

        for box in results.boxes:
            if int(box.cls[0]) != 0:  # person only
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            for idx, poly in enumerate(region_polygons):
                if iou_bbox_roi((x1, y1, x2, y2), poly) > 0.01:
                    current_inside_counts[idx] += 1
                    cv2.putText(frame, f"ROI {idx+1}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        for idx, count in enumerate(current_inside_counts):
            if count > 0 and not human_inside[idx]:
                print(f"[ALERT] Human ENTERED ROI {idx+1} (camera {camera_index})")
                human_inside[idx] = True
            elif count == 0 and human_inside[idx]:
                print(f"[ALERT] Human EXITED ROI {idx+1} (camera {camera_index})")
                x_min, y_min, x_max, y_max = polygon_to_bbox(region_polygons[idx])
                exit_crop = latest_frame[y_min:y_max, x_min:x_max]
                res = send_to_gpu([exit_crop])
                res_per_roi[idx] = res
                save_results(res_per_roi)
                human_inside[idx] = False

        cv2.imshow("Live Detection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC 로 종료
            break
        elif key == ord("p"):  # p key로 전환
            new_index = (camera_index+1) if camera_index != camera_index_list[-1] else 0
            switch_camera(new_index)
            # reset ROI states for new camera
            human_inside = [False] * len(region_polygons)
            res_per_roi = [0] * len(region_polygons)
            save_results(res_per_roi)

    cv2.destroyAllWindows()
    running = False

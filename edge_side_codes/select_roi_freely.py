import cv2
import numpy as np
import requests
import threading
import time
import io
from ultralytics import YOLO

CAMERA_INDEX = 0  # USB camera index (0 = default webcam)
MODEL_URL = "http://127.0.0.1:8000/analyze" # MLX의 경우 0.0.0.0:8501 사용중
WIDTH, HEIGHT = 1280, 720
img_size = 396 # 224 로 tested before

latest_frame = None
running = True
selected_regions = []
points = [] 
temp_frame = None


def reader():
    global latest_frame, running
    cap = cv2.VideoCapture(CAMERA_INDEX) # set to video name if 저장된 비디오로 추론 원할 시
    if not cap.isOpened():
        print("Cannot open video")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = 1.0 / fps if fps > 0 else 1/30  # default to 30fps

    print(f"Video FPS: {fps}")
    while running:
        ret, frame = cap.read()
        if not ret:
            print("End of video.")
            break
        latest_frame = cv2.resize(frame, (WIDTH, HEIGHT))
        time.sleep(delay)  # match original playback speed
    cap.release()


threading.Thread(target=reader, daemon=True).start()


def mouse_callback(event, x, y, flags, param):
    global points, temp_frame
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        cv2.circle(temp_frame, (x, y), 5, (0, 255, 255), -1)
        if len(points) == 4:
            cv2.polylines(temp_frame, [np.array(points)], isClosed=True, color=(0, 255, 255), thickness=2)
        cv2.imshow("Select ROI", temp_frame)

# Send images to FastAPI server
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

from shapely.geometry import Polygon, box

roi_human_status = {}  # 사람 있는지 체크

def compute_iou_poly(poly_pts, bbox):
    """Compute IoU between ROI polygon and YOLO bbox."""
    poly = Polygon(poly_pts)
    rect = box(bbox[0], bbox[1], bbox[2], bbox[3])
    if not poly.is_valid or not rect.is_valid:
        return 0.0
    return poly.intersection(rect).area / poly.union(rect).area

def crop_polygon(image, pts):
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], (255, 255, 255))
    return cv2.bitwise_and(image, mask)


# Global variables for mouse callback
points = []
selected_regions = []

def mouse_callback(event, x, y, flags, param):
    global points, temp_frame
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        cv2.circle(temp_frame, (x, y), 5, (0, 255, 0), -1)
        if len(points) > 1:
            cv2.line(temp_frame, points[-2], points[-1], (255, 0, 0), 2)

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


import json
def save_results(results):
    with open("latest_result.json", "w") as f:
        json.dump(results, f)

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    print("Waiting for first camera frame...")
    while latest_frame is None:
        time.sleep(0.1)

    first_frame = latest_frame.copy()
    temp_frame = first_frame.copy()

    region_polygons = []
    cv2.namedWindow("Select ROI")
    cv2.setMouseCallback("Select ROI", mouse_callback)

    print("Click 4 corners (top-left → top-right → bottom-right → bottom-left) for each region.")
    print("Press 'n' to confirm selection. Press 'q' when done selecting all regions.")

    while True:
        cv2.imshow("Select ROI", temp_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("n"):
            if len(points) == 4:
                region_polygons.append(np.array(points))
                print(f"Saved region {len(region_polygons)}")
                points.clear()
                temp_frame = first_frame.copy()
            else:
                print("Please click exactly 4 points before pressing 'n'.")
        elif key == ord("q"):
            if len(points) == 4:
                region_polygons.append(np.array(points))
                print(f"Saved region {len(region_polygons)}")
            break

    cv2.destroyAllWindows()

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
            if int(box.cls[0]) != 0:  # person
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            for idx, poly in enumerate(region_polygons):
                if iou_bbox_roi((x1, y1, x2, y2), poly) > 0.01: # 0.1, 0.05, 0.2
                    current_inside_counts[idx] += 1
                    cv2.putText(frame, f"ROI {idx+1}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        for idx, count in enumerate(current_inside_counts):
            if count > 0 and not human_inside[idx]:
                print(f"[ALERT] Human ENTERED ROI {idx+1}")
                human_inside[idx] = True
            elif count == 0 and human_inside[idx]:
                print(f"[ALERT] Human EXITED ROI {idx+1}")
                x_min, y_min, x_max, y_max = polygon_to_bbox(region_polygons[idx])
                exit_crop = latest_frame[y_min:y_max, x_min:x_max]
                res = send_to_gpu([exit_crop])
                res_per_roi[idx] = res
                print(res_per_roi)
                save_results(res_per_roi)
                human_inside[idx] = False

        cv2.imshow("Live Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cv2.destroyAllWindows()
    running = False

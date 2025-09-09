import cv2
import numpy as np
import requests
import os
import json
from ultralytics import YOLO
import glob

# ------------------ Config ------------------
MODEL_URL = "http://127.0.0.1:8000"
WIDTH, HEIGHT = 1280, 720
img_size = 396
DEMO_FOLDER = "demo_imgs"
# -------------------------------------------

def load_roi_preset(index):
    global item_name
    preset_map = {
        0: "saved_roi_data/roi_preset_1.json",
        1: "saved_roi_data/roi_preset_2.json",
        2: "saved_roi_data/roi_preset_5.json",
        3: "saved_roi_data/roi_preset_6.json",

    }
    path = preset_map.get(index)
    if not os.path.exists(path):
        raise FileNotFoundError(f"ROI preset file not found: {path}")
    with open(path, "r") as f:
        data = json.load(f)

    orig_w, orig_h = data["frame_size"]
    items = data["items"]
    item_name = list(data["items"].keys())
    region_polygons = []
    for name, pts in items.items():
        abs_pts = [(int(x * WIDTH), int(y * HEIGHT)) for (x, y) in pts]
        region_polygons.append(np.array(abs_pts))

    return region_polygons

def polygon_to_bbox(polygon):
    x_min = min([p[0] for p in polygon])
    y_min = min([p[1] for p in polygon])
    x_max = max([p[0] for p in polygon])
    y_max = max([p[1] for p in polygon])
    return x_min, y_min, x_max, y_max

def send_to_gpu(images):
    files = []
    for i, img in enumerate(images):
        resized = cv2.resize(img, (img_size, img_size))
        _, buffer = cv2.imencode('.jpg', resized)
        files.append(('images', (f'image_{i}.jpg', buffer.tobytes(), 'image/jpeg')))
    try:
        res = requests.post(MODEL_URL + "/analyze", files=files)
        return res.json()['results']
    except Exception as e:
        print("Request failed:", e)
        return None

# prompt에서 세어야할 물건 이름을 바꾸며 호출하는 메서드
def send_to_gpu_with_name(item_name, images):
    files = []

    data = {"item_names": json.dumps(item_name)}
    # print(data)
    for i, img in enumerate(images):
        resized = cv2.resize(img, (img_size, img_size))
        _, buffer = cv2.imencode('.jpg', resized)
        files.append(('images', (f'image_{i}.jpg', buffer.tobytes(), 'image/jpeg')))
    try:
        res = requests.post(MODEL_URL + "/analyze_by_item", data, files=files)
        return res.json()['results']
    except Exception as e:
        print("Request failed:", e)
        return None

def save_results(results):
    with open("latest_result.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    model = YOLO("yolov8n.pt")


    image_paths = sorted(glob.glob(os.path.join(DEMO_FOLDER, "*.*")))
    print(image_paths)
    if not image_paths:
        print("No images found in demo_imgs/")
        exit()

    camera_index = 0

    for img_idx, img_path in enumerate(image_paths):
        print(f"\nProcessing image {img_idx+1}/{len(image_paths)}: {img_path}")
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"Failed to load {img_path}, skipping...")
            camera_index += 1
            continue

        frame = cv2.resize(frame, (WIDTH, HEIGHT))
        
        try:
            region_polygons = load_roi_preset(camera_index)
        except FileNotFoundError:
            print(f"No ROI preset found for index {camera_index}, skipping this image.")
            camera_index += 1
            continue

        human_inside = [False] * len(region_polygons)
        res_per_roi = [0] * len(region_polygons)

        while True:
            display_frame = frame.copy()
            overlay = display_frame.copy()
            for poly in region_polygons:
                cv2.polylines(display_frame, [poly], True, (0, 255, 255), 2)
                cv2.fillPoly(overlay, [poly], (0, 255, 255))
            display_frame = cv2.addWeighted(overlay, 0.3, display_frame, 0.75, 0)

            results = model(frame, conf=0.7, verbose=False)[0]
            for box in results.boxes:
                if int(box.cls[0]) != 0:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(display_frame, (cx, cy), 5, (0, 0, 255), -1)

                for idx, poly in enumerate(region_polygons):
                    rx1, ry1, rx2, ry2 = polygon_to_bbox(poly)
                    if x1 < rx2 and x2 > rx1 and y1 < ry2 and y2 > ry1:
                        human_inside[idx] = True
                        cv2.putText(display_frame, f"ROI {idx+1}", (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("Demo Image Detection", display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                exit()
            elif key == ord("s"):  # send ROI crops to GPU
                cropped_rois = []
                for idx, poly in enumerate(region_polygons):
                    x_min, y_min, x_max, y_max = polygon_to_bbox(poly)
                    cropped = frame[y_min:y_max, x_min:x_max]
                    cropped_rois.append(cropped)
                    print(f"Sending {len(cropped_rois)} ROI crops to GPU...")

                res = send_to_gpu_with_name(item_name, cropped_rois)
                res_per_roi = res if res else res_per_roi
                print("Number of items: ", res_per_roi)
                save_results(res_per_roi)
            elif key == ord("p"):  # next image
                save_results(res_per_roi)
                cv2.destroyAllWindows()
                camera_index += 1  # increment preset index for next image
                break

    print("All images processed.")
    cv2.destroyAllWindows()

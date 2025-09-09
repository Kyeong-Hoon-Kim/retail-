import cv2
import numpy as np
import requests
import threading
import time
import io

RTSP_URL = "rtsp://admin:Dreamhunt1!@192.168.2.200:554/profile2/media.smp"
WIDTH, HEIGHT = 1280, 720

img_size = 224

latest_frame = None
running = True
selected_regions = []
points = []
temp_frame = None


def reader():
    global latest_frame, running
    while running:
        cap = cv2.VideoCapture(RTSP_URL)
        if not cap.isOpened():
            print("Cannot open RTSP, retrying...")
            time.sleep(2)
            continue

        print("RTSP Stream Opened")
        while running:
            ret, frame = cap.read()
            if not ret:
                print("Frame grab failed, retrying...")
                break
            latest_frame = cv2.resize(frame, (WIDTH, HEIGHT))
        cap.release()

threading.Thread(target=reader, daemon=True).start()


def crop_polygon(image, pts):
    rect = cv2.boundingRect(np.array(pts))
    x, y, w, h = rect
    crop = image[y:y+h, x:x+w].copy()
    pts_shifted = np.array(pts) - [x, y]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts_shifted], 255)
    crop = cv2.bitwise_and(crop, crop, mask=mask)
    return crop


def mouse_callback(event, x, y, flags, param):
    global points, temp_frame
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        cv2.circle(temp_frame, (x, y), 5, (0, 255, 255), -1)
        if len(points) == 4:
            cv2.polylines(temp_frame, [np.array(points)], isClosed=True, color=(0, 255, 255), thickness=2)
        cv2.imshow("Select ROI", temp_frame)


def send_to_gpu(images):
    files = []
    for i, img in enumerate(images):
        resized = cv2.resize(img, (img_size, img_size))
        _, buffer = cv2.imencode('.jpg', resized)
        files.append(('images', (f'image_{i}.jpg', buffer.tobytes(), 'image/jpeg')))

    try:
        res = requests.post("http://127.0.0.1:8000/analyze", files=files)
        print("Status code:", res.status_code)
        if res.status_code == 200:
            print("Server response:", res.json())
        else:
            print("Error:", res.text)
    except Exception as e:
        print("Request failed:", e)


if __name__ == "__main__":
    print("Waiting for first RTSP frame...")

    # Store all region polygons used (in original coordinates)
    region_polygons = []
    while latest_frame is None:
        time.sleep(0.1)

    first_frame = latest_frame.copy()
    temp_frame = first_frame.copy()

    cv2.namedWindow("Select ROI")
    cv2.setMouseCallback("Select ROI", mouse_callback)

    print("Click 4 corners (top-left → top-right → bottom-right → bottom-left) for each region.")
    print("Press 'n' to confirm selection. Press 'q' when done selecting all regions.")

    while True:
        cv2.imshow("Select ROI", temp_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("n"):
            if len(points) == 4:
                crop = crop_polygon(first_frame, points)
                selected_regions.append(crop)
                region_polygons.append(np.array(points))
                print(f"Saved region {len(selected_regions)}")
                points.clear()
                temp_frame = first_frame.copy()
            else:
                print("Please click exactly 4 points before pressing 'n'.")

        elif key == ord("q"):
            if len(points) == 4:
                crop = crop_polygon(first_frame, points)
                selected_regions.append(crop)
                region_polygons.append(np.array(points))
                print(f"Saved region {len(selected_regions)}")
            print("Sending images to server...")
            break

    cv2.destroyAllWindows()
    print(len(selected_regions))
    send_to_gpu(selected_regions)

        # === Live view with shaded regions ===
    print("Starting live video with selected regions shaded. Press 'Esc' to quit.")
    cv2.namedWindow("Live View")

    overlay_color = (0, 255, 255)  # Yellow shade
    alpha = 0.4  # Transparency

    while True:
        if latest_frame is None:
            continue

        frame = latest_frame.copy()
        overlay = frame.copy()

        # Draw all shaded regions
        for poly in region_polygons:
            cv2.fillPoly(overlay, [poly], overlay_color)

        # Blend overlay
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        cv2.imshow("Live View", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cv2.destroyAllWindows()
    running = False  # Stop RTSP reader thread

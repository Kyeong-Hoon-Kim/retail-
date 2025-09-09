import cv2
import numpy as np
import requests
import uuid

# Configuration
IMAGE_PATH = "bread_two_pic.jpg"
IMG_SIZE = 224  # Resize for your model
selected_regions = []
points = []
region_polygons = []

# Crop polygonal region
def crop_polygon(image, pts):
    rect = cv2.boundingRect(np.array(pts))
    x, y, w, h = rect
    crop = image[y:y+h, x:x+w].copy()
    pts_shifted = np.array(pts) - [x, y]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts_shifted], 255)
    crop = cv2.bitwise_and(crop, crop, mask=mask)
    return crop

# Mouse callback for selecting 4 points
def mouse_callback(event, x, y, flags, param):
    global points, temp_img
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        cv2.circle(temp_img, (x, y), 5, (0, 255, 255), -1)
        if len(points) == 4:
            cv2.polylines(temp_img, [np.array(points)], isClosed=True, color=(0, 255, 255), thickness=2)
        cv2.imshow("Select ROI", temp_img)

# Send images to FastAPI server
def send_to_gpu(images):
    files = []
    for i, img in enumerate(images):
        # resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        # _, buffer = cv2.imencode('.jpg', resized)
        _, buffer = cv2.imencode('.jpg', img)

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
    original_img = cv2.imread(IMAGE_PATH)
    if original_img is None:
        print(f"Failed to load image: {IMAGE_PATH}")
        exit()

    temp_img = original_img.copy()
    cv2.namedWindow("Select ROI")
    cv2.setMouseCallback("Select ROI", mouse_callback)

    print("Click 4 corners (top-left → top-right → bottom-right → bottom-left) for each region.")
    print("Press 'n' to confirm selection. Press 'q' when done selecting all regions.")

    while True:
        cv2.imshow("Select ROI", temp_img)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("n"):
            if len(points) == 4:
                crop = crop_polygon(original_img, points)
                selected_regions.append(crop)
                region_polygons.append(np.array(points))
                print(f"Saved region {len(selected_regions)}")
                points.clear()
                temp_img = original_img.copy()
            else:
                print("Please click exactly 4 points before pressing 'n'.")

        elif key == ord("q"):
            if len(points) == 4:
                crop = crop_polygon(original_img, points)
                selected_regions.append(crop)
                region_polygons.append(np.array(points))
                print(f"Saved region {len(selected_regions)}")
            print("Sending images to server...")
            break

    cv2.destroyAllWindows()
    print(f"Total cropped regions: {len(selected_regions)}")
    send_to_gpu(selected_regions)


    overlay = original_img.copy()
    for poly in region_polygons:
        cv2.fillPoly(overlay, [poly], (0, 255, 255))
    shaded = cv2.addWeighted(overlay, 0.4, original_img, 0.6, 0)

    cv2.imshow("Shaded Regions", shaded)
    print("Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

import cv2
import numpy as np
import requests
import json

# === CONFIG ===
IMAGE_PATH = "for_test_4.jpg"

set_model_quality = "10s_model"

if set_model_quality == "10s_model":
    img_size = 196
elif set_model_quality == "15s_model":
    img_size = 256
elif set_model_quality == "30s_model":
    img_size = 396

# === FUNCTIONS ===
def send_to_gpu():
    res = requests.post("http://0.0.0.0:8051/analyze")
    print("Status code:", res.status_code)
    if res.status_code == 200:
        try:
            result = res.json().get("result", [])
            with open("latest_result.json", "w") as f:
                json.dump(result, f)
            print("Saved latest_result.json")
        except Exception as e:
            print("Failed to parse response:", e)
            print("Raw text:", res.text)
    else:
        print("Error:", res.text)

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

# === LOAD IMAGE ===
image = cv2.imread(IMAGE_PATH)
if image is None:
    print(f"Could not load image: {IMAGE_PATH}")
    exit()

roi_rect = []
temp_frame = image.copy()

def draw_rectangle(event, x, y, flags, param):
    global roi_rect, temp_frame
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_rect[:] = [(x, y)]
    elif event == cv2.EVENT_LBUTTONUP:
        roi_rect.append((x, y))
        cv2.rectangle(temp_frame, roi_rect[0], roi_rect[1], (0, 255, 255), 2)
        cv2.imshow("Select ROI", temp_frame)

cv2.namedWindow("Select ROI")
cv2.setMouseCallback("Select ROI", draw_rectangle)

print("Drag to select ROI, then press any key to continue...")
while True:
    cv2.imshow("Select ROI", temp_frame)
    if cv2.waitKey(1) & 0xFF != 255:
        break

cv2.destroyWindow("Select ROI")

if len(roi_rect) != 2:
    print("ROI selection failed.")
    exit()

(x1, y1), (x2, y2) = roi_rect
x1, x2 = sorted([x1, x2])
y1, y2 = sorted([y1, y2])
roi_coord = [x1, x2, y1, y2]

# === Draw ROI + Grid on copy ===
frame_with_grid = image.copy()
cv2.rectangle(frame_with_grid, (x1, y1), (x2, y2), (0, 255, 255), 2)
draw_grid_on_roi(frame_with_grid, roi_coord)

cv2.imshow("ROI with Grid", frame_with_grid)
print("Press any key to crop and process...")
cv2.waitKey(0)
cv2.destroyAllWindows()

# === Crop ROI & Save 9 Sharpened Grids ===
roi_crop = image[y1:y2, x1:x2]
cv2.imwrite("roi_selected.jpg", roi_crop)
print("Saved ROI as roi_selected.jpg")

height, width = roi_crop.shape[:2]
crop_w = width // 3
crop_h = height // 3

curr_num = 1
for i in range(3):
    for j in range(3):
        left = j * crop_w
        upper = i * crop_h
        right = left + crop_w if j < 2 else width
        lower = upper + crop_h if i < 2 else height

        cropped = roi_crop[upper:lower, left:right]
        cropped = cv2.resize(cropped, (img_size, img_size))

        gray_img = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray_img, cv2.CV_64F)
        laplacian = cv2.convertScaleAbs(laplacian)
        laplacian_color = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2BGR)
        sharpened = cv2.addWeighted(cropped, 1.0, laplacian_color, 1.0, 0)

        cv2.imwrite(f"sharpened_{curr_num}.jpg", sharpened)
        curr_num += 1

print("Saved 9 sharpened crops.")

# === Send to GPU ===
send_to_gpu()

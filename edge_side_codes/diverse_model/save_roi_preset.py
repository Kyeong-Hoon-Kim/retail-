import cv2
import json
import os

points = []
all_items = {}
frame = None
clone = None
frozen = False

def mouse_callback(event, x, y, flags, param):
    global points, frame, frozen
    if frozen and event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow("Frozen Frame - Select 4 Points", frame)

def main():
    global points, all_items, frame, clone, frozen

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        return

    h, w = frame.shape[:2]  # original size
    clone = frame.copy()
    frozen = True
    cv2.imshow("Frozen Frame - Select 4 Points", frame)

    cv2.setMouseCallback("Frozen Frame - Select 4 Points", mouse_callback)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('n'):
            if len(points) == 4:
                # normalize
                norm_points = [(x / w, y / h) for (x, y) in points]
                item_name = input("Enter a name for this ROI: ").strip()
                if not item_name:
                    item_name = f"item_{len(all_items)+1}"  # fallback default
                all_items[item_name] = norm_points
                print(f"{item_name} saved: {norm_points}")
                points = []
                frame = clone.copy()
                cv2.imshow("Frozen Frame - Select 4 Points", frame)
            else:
                print("You must select exactly 4 points before pressing 'n'.")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    save_dir = "saved_roi_data"
    os.makedirs(save_dir, exist_ok=True)

    existing_files = [f for f in os.listdir(save_dir) if f.startswith("roi_preset_") and f.endswith(".json")]
    next_index = len(existing_files) + 1

    save_path = os.path.join(save_dir, f"roi_preset_{next_index}.json")

    with open(save_path, "w") as f:
        json.dump({
            "frame_size": [w, h],
            "items": all_items
        }, f, indent=4)

    print(f"All items saved to {save_path}")

if __name__ == "__main__":
    main()

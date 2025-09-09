import cv2
import json
import os
import glob

points = []
all_items = {}
frame = None
clone = None
frozen = False
current_img_index = 0
images = []

def mouse_callback(event, x, y, flags, param):
    global points, frame, frozen
    if frozen and event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow("Image - Select 4 Points", frame)

def save_json(image_path, all_items, w, h):
    save_dir = "saved_roi_data"
    os.makedirs(save_dir, exist_ok=True)

    # count existing ROI files to determine new index
    existing_files = glob.glob(os.path.join(save_dir, "roi_preset_*.json"))
    new_index = len(existing_files) + 1

    save_path = os.path.join(save_dir, f"roi_preset_{new_index}.json")

    with open(save_path, "w") as f:
        json.dump({
            "frame_size": [w, h],
            "items": all_items
        }, f, indent=4)

    print(f"All items saved to {save_path}")

def main():
    global points, all_items, frame, clone, frozen, current_img_index, images

    # load images
    images = sorted(glob.glob("demo_imgs/*.*"))
    if not images:
        print("No images found in demo_imgs/")
        return

    while current_img_index < len(images):
        img_path = images[current_img_index]
        print(f"\nOpening image {current_img_index+1}/{len(images)}: {img_path}")
        
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"Could not read {img_path}, skipping.")
            current_img_index += 1
            continue

        h, w = frame.shape[:2]
        clone = frame.copy()
        frozen = True
        all_items = {}
        points.clear()

        cv2.imshow("Image - Select 4 Points", frame)
        cv2.setMouseCallback("Image - Select 4 Points", mouse_callback)

        while True:
            key = cv2.waitKey(1) & 0xFF

            if key == ord('n'):
                if len(points) == 4:
                    # normalize
                    norm_points = [(x / w, y / h) for (x, y) in points]
                    item_name = input("Enter a name for this ROI: ").strip()
                    if not item_name:
                        item_name = f"item_{len(all_items)+1}"
                    all_items[item_name] = norm_points
                    print(f"{item_name} saved: {norm_points}")
                    points.clear()
                    frame = clone.copy()
                    cv2.imshow("Image - Select 4 Points", frame)
                else:
                    print("You must select exactly 4 points before pressing 'n'.")

            elif key == ord('p'):  # proceed to next image
                if all_items:  # save only if there are ROIs
                    save_json(img_path, all_items, w, h)
                current_img_index += 1
                cv2.destroyAllWindows()
                break

            elif key == ord('q'):  # quit early
                cv2.destroyAllWindows()
                return

    print("All images processed.")

if __name__ == "__main__":
    main()

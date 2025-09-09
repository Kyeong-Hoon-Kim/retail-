from fastapi import FastAPI, UploadFile, File, Form
from models.qwen_vl_wrapper import analyze_shelf_image
from models.qwen_vl_wrapper import analyze_item_image
from PIL import Image
from typing import List, Optional
import json
app = FastAPI()

# Global variable to store the last results (list)
latest_result: Optional[List[str]] = None

@app.post("/analyze")
async def analyze(images: List[UploadFile] = File(...)):
    global latest_result

    results = []

    for i, image_file in enumerate(images):
        # Read image bytes
        with open(f"dummy_{i}.jpg", "wb") as f:
            f.write(await image_file.read())
        temp = Image.open(f"dummy_{i}.jpg").convert("RGB")
        # Run inference

        result = analyze_shelf_image(temp)

        results.append(result)

    # Store results globally
    latest_result = results

    return {"results": results}


@app.post("/analyze_by_item")
async def analyze_by_item(item_names: str = Form(...), images: List[UploadFile] = File(...)):
    global latest_result

    results = []
    item_names = json.loads(item_names)
    for i, image_file in enumerate(images):
        # Read image bytes
        with open(f"dummy_{i}.jpg", "wb") as f:
            f.write(await image_file.read())
        temp = Image.open(f"dummy_{i}.jpg").convert("RGB")
        # Run inference

        result = analyze_item_image(item_names[i], temp)

        results.append(result)

    # Store results globally
    latest_result = results

    return {"results": results}


@app.get("/latest_result")
def get_latest_result():
    if latest_result is None:
        return {"status": "No result available yet"}
    return {"results": latest_result}

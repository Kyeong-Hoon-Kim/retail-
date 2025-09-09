from fastapi import FastAPI, UploadFile, File
from models.qwen_vl_wrapper import analyze_shelf_image
from PIL import Image
from typing import List, Optional

app = FastAPI()

# Global variable to store the last results (list)
latest_result: Optional[List[str]] = None

@app.post("/analyze")
async def analyze(images: List[UploadFile] = File(...)):
    global latest_result

    results = []

    for i, image_file in enumerate(images):
        # Read image bytes
        with open("dummy.jpg", "wb") as f:
            f.write(await image_file.read())
        temp = Image.open("dummy.jpg").convert("RGB")
        # Run inference

        result = analyze_shelf_image(temp)

        results.append(result)

    # Store results globally
    latest_result = results

    return {"results": results}


@app.get("/latest_result")
def get_latest_result():
    if latest_result is None:
        return {"status": "No result available yet"}
    return {"results": latest_result}

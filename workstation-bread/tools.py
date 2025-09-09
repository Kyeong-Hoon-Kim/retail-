from langchain.tools import tool
from PIL import Image
from models.qwen_vl_wrapper import analyze_shelf_image
from models.text_reasoner import analyze_output
from model.interpreter import interpret_output

@tool
def extract_shelf_data(img_path: str) -> str:
    img = Image.open(img_path).convert("RGB")
    texts = analyze_shelf_image(img)
    return "\n".join([f"{i+1}층: {txt}" for i, txt in enumerate(texts)])

@tool
def diagnose_stock_issue(layer_texts: str) -> str:
    lines = layer_texts.strip().split("\n")
    return analyze_output(lines)

@tool
def interpret_output(shelve_summary: str) -> str:
    # lines = shelve_summary.strip().split("\n")
    return interpret_output(shelve_summary)


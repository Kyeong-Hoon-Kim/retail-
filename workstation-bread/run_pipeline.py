from utils.image_loader import load_images
from models.qwen_vl_wrapper import analyze_shelf_image
from models.text_reasoner import analyze_output
from models.interpreter import interpret_output
from utils import config

def run_batch_analysis():
    images, labels = load_images(config.exp_type)
    previous_summary = None

    for i, img in enumerate(images):
        print(f"\n[Image {i+1}]")
        layer_outputs = analyze_shelf_image(img)
        summary = "\n".join([f"{j+1}층: {txt}" for j, txt in enumerate(layer_outputs)])
        print(summary)

        if config.set_analysis_true and previous_summary:
            print("\n[Stock Change Reasoning]")
            analysis = analyze_output(previous_summary, summary)
            print(analysis)
            interpreted = interpret_output(analysis)
            print(interpreted)

        previous_summary = summary

if __name__ == "__main__":
    run_batch_analysis()

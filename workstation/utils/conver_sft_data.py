import json
from pathlib import Path

input_file = "sft_data.json"  
output_file = "train_data.jsonl"

with open(input_file, "r") as f:
    data = json.load(f)

with open(output_file, "w") as f:
    for item in data:
        entry = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant that counts items in images."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": item["image_path"]},
                        {"type": "text", "text": item["question"]}
                    ]
                },
                {"role": "assistant", "content": item["answer"]}
            ]
        }
        f.write(json.dumps(entry) + "\n")

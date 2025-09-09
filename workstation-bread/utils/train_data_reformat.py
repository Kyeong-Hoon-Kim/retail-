import json

# Paths
input_file = "train_data.jsonl"
output_file = "train_data_reformatted.jsonl"

with open(input_file, "r") as infile, open(output_file, "w") as outfile:
    for line in infile:
        example = json.loads(line)
        
        system_msg = None
        user_msg = None
        assistant_msg = None
        image_path = None

        for m in example["messages"]:
            role = m["role"]
            if role == "system":
                system_msg = m["content"]
            elif role == "user":
                # Extract text & image
                for part in m["content"]:
                    if part["type"] == "image":
                        image_path = part["image"]
                    elif part["type"] == "text":
                        user_msg = part["text"]
            elif role == "assistant":
                assistant_msg = m["content"]

        new_example = {
            "images": image_path,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg}
            ]
        }

        outfile.write(json.dumps(new_example) + "\n")

print(f"✅ Reformatted dataset written to: {output_file}")

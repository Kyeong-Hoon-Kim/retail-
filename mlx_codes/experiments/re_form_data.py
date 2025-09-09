new_gt = [4,2,1,3,2,3,2,2,0,4,2,0,3,3,3,2,2,0,4,0,0,3,3,0,2,2,0,4,1,1,3,0,1,2,2,2,4,1,1,3,0,1,2,2,2,4,1,1,3,0,1,2,2,2,4,1,1,3,0,1,2,2,2,4,1,1,3,0,1,2,2,2,3,1,0,3,0,1,2,2,2,3,1,0,3,0,1,2,2,2,3,1,0,3,0,1,2,2,2,3,1,2,3,0,1,2,3,2,3,1,2,3,0,1,2,3,2,3,1,2,3,0,1,2,3,2,3,1,2,3,0,1,2,3,2,0,0,2,3,0,1,2,3,2,0,5,0,3,1,1,2,3,2,1,3,1,3,1,1,2,3,2,1,3,1,3,1,1,2,3,2,1,3,1,3,1,1,2,3,2,1,3,1,3,0,0,2,3,2,1,3,1,3,0,2,2,3,2,1,3,1,3,0,2,2,3,2,1,3,2,3,1,2,2,3,2,1,3,2,3,1,2,2,3,2]
import json
from pathlib import Path

# === Paths ===
jsonl_path = Path("./mlx_train_data.jsonl")
fixed_path = jsonl_path.with_name("mlx_train_data_fixed.jsonl")

# === Load your correct GT list ===

# === Safety checks ===
lines = jsonl_path.read_text().splitlines()
assert len(lines) == len(new_gt), f"Line count ({len(lines)}) != GT count ({len(new_gt)})"

# === Rewrite ===
fixed_lines = []
for line, gt in zip(lines, new_gt):
    entry = json.loads(line)
    entry["messages"][-1]["content"] = str(gt)
    fixed_lines.append(json.dumps(entry, ensure_ascii=False))

fixed_path.write_text("\n".join(fixed_lines) + "\n")

print(f"✅ New JSONL saved as: {fixed_path}")
print(f"Example: {fixed_lines[0]}")

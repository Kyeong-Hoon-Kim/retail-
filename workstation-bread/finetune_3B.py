import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, TrainingArguments, Trainer
from peft import get_peft_model, LoraConfig, TaskType
from torch.utils.data import Dataset
from PIL import Image
import json

# Load model and processor
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

processor = AutoProcessor.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct",
    trust_remote_code=True
)

# Enable gradient computation for vision tower
model.config.use_cache = False
if hasattr(model, 'vision_tower') and model.vision_tower is not None:
    model.vision_tower.requires_grad_(True)

# LoRA config
peft_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    modules_to_save=None,
)

# Apply LoRA
model = get_peft_model(model, peft_config)

# Enable training mode and ensure gradients
model.train()
model.print_trainable_parameters()

class QwenVLFinetuneDataset(Dataset):
    def __init__(self, jsonl_file):
        self.data = []
        with open(jsonl_file, 'r') as f:
            for line in f:
                self.data.append(json.loads(line.strip()))
        print(f"Loaded {len(self.data)} examples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]["messages"]
        
        # Extract the conversation components
        system_msg = item[0]["content"]
        user_content = item[1]["content"]
        assistant_answer = item[2]["content"]
        
        # Find image path and text from user content
        image_path = None
        user_text = ""
        
        for content in user_content:
            if content["type"] == "image":
                image_path = content["image"]
            elif content["type"] == "text":
                user_text = content["text"]
        
        # Load image
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            image = Image.new('RGB', (224, 224), color='white')
        
        # Create the conversation format that Qwen2.5-VL expects
        messages = [
            {
                "role": "system",
                "content": system_msg
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_text}
                ]
            },
            {
                "role": "assistant", 
                "content": assistant_answer
            }
        ]
        
        # Apply chat template
        text = processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=False
        )
        
        # Process the inputs
        inputs = processor(
            text=[text],
            images=[image],
            padding=False, # padding은 collator에서 적용됨
            return_tensors="pt"
        )
        
        # Extract tensors and remove batch dimension
        input_ids = inputs['input_ids'].squeeze(0)
        attention_mask = inputs['attention_mask'].squeeze(0)
        
        # Handle pixel values and image metadata
        pixel_values = inputs.get('pixel_values')
        if pixel_values is not None:
            pixel_values = pixel_values.squeeze(0)
        
        image_grid_thw = inputs.get('image_grid_thw')
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.squeeze(0)
        
        # Create labels - mask input tokens, only train on assistant response
        labels = input_ids.clone()
        
        # Find assistant response start
        assistant_token = "<|im_start|>assistant"
        try:
            text_for_find = processor.tokenizer.decode(input_ids)
            assistant_start_idx = text_for_find.find(assistant_token)
            if assistant_start_idx != -1:
                prefix_text = text_for_find[:assistant_start_idx + len(assistant_token)]
                prefix_tokens = processor.tokenizer.encode(prefix_text, add_special_tokens=False)
                labels[:len(prefix_tokens)] = -100
            else:
                labels[:-20] = -100
        except:
            labels[:-20] = -100
        
        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        
        if pixel_values is not None:
            result["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            result["image_grid_thw"] = image_grid_thw
            
        return result

def collate_fn(batch):
    # Find max length for padding
    max_length = max(len(item["input_ids"]) for item in batch)
    
    # Initialize lists
    input_ids_list = []
    attention_mask_list = []
    labels_list = []
    pixel_values_list = []
    image_grid_thw_list = []
    
    for item in batch:
        # Current length
        current_length = len(item["input_ids"])
        pad_length = max_length - current_length
        
        # Pad input_ids
        padded_input_ids = torch.cat([
            item["input_ids"],
            torch.full((pad_length,), processor.tokenizer.pad_token_id, dtype=item["input_ids"].dtype)
        ])
        input_ids_list.append(padded_input_ids)
        
        # Pad attention_mask
        padded_attention_mask = torch.cat([
            item["attention_mask"],
            torch.zeros(pad_length, dtype=item["attention_mask"].dtype)
        ])
        attention_mask_list.append(padded_attention_mask)
        
        # Pad labels
        padded_labels = torch.cat([
            item["labels"],
            torch.full((pad_length,), -100, dtype=item["labels"].dtype)
        ])
        labels_list.append(padded_labels)
        
        # Collect image data
        if "pixel_values" in item and item["pixel_values"] is not None:
            pixel_values_list.append(item["pixel_values"])
        if "image_grid_thw" in item and item["image_grid_thw"] is not None:
            image_grid_thw_list.append(item["image_grid_thw"])
    
    # Stack everything
    result = {
        "input_ids": torch.stack(input_ids_list),
        "attention_mask": torch.stack(attention_mask_list),
        "labels": torch.stack(labels_list),
    }
    
    if pixel_values_list:
        result["pixel_values"] = torch.stack(pixel_values_list)
    if image_grid_thw_list:
        result["image_grid_thw"] = torch.stack(image_grid_thw_list)
    
    return result

# Create dataset
train_dataset = QwenVLFinetuneDataset("train_data.jsonl")

# Training arguments
training_args = TrainingArguments(
    output_dir="./qwen2.5-vl-3b-lora",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=1e-4,
    logging_dir="./logs",
    logging_steps=5,
    save_steps=100,
    save_total_limit=2,
    bf16=True,
    remove_unused_columns=False,
    dataloader_pin_memory=False,
    gradient_checkpointing=False,
    warmup_steps=20,
    weight_decay=0.01,
    max_grad_norm=1.0,
    lr_scheduler_type="cosine",
    report_to=None,
)


class QwenVLTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        
        labels = inputs.get("labels")
        outputs = model(**inputs)
        
        if labels is not None:
            logits = outputs.get("logits")
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_fct = torch.nn.CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, shift_logits.size(-1))
            shift_labels = shift_labels.view(-1)
            
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)
        else:
            loss = outputs.get("loss")
        
        return (loss, outputs) if return_outputs else loss

# Create trainer with custom trainer class
trainer = QwenVLTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=collate_fn,
)

# Start training
print("Starting training...")
print(f"Total training steps: {len(train_dataset) * training_args.num_train_epochs // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)}")

trainer.train()

# Save the LoRA adapter
print("Saving LoRA adapter...")
model.save_pretrained("./qwen2.5-vl-3b-lora-final")
processor.save_pretrained("./qwen2.5-vl-3b-lora-final")

print("Training completed!")


print("\nTesting the trained model...")
model.eval()
with torch.no_grad():
    test_item = train_dataset[0]
    test_input = {k: v.unsqueeze(0) if isinstance(v, torch.Tensor) else v for k, v in test_item.items()}
    test_input = {k: v for k, v in test_input.items() if k != 'labels'}
    
    outputs = model.generate(
        **test_input,
        max_new_tokens=10,
        do_sample=False,
        temperature=1.0,
    )
    
    response = processor.tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Test response: {response}")
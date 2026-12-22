import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

model_id = "Qwen/Qwen2.5-1.5B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

peft_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=8,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)

dataset = load_dataset("json", data_files="dataset.json")

def format_dataset(example):
    texts = []
    for inst, inp, out in zip(example["instruction"], example["input"], example["output"]):
        text = f"<|im_start|> system\n{inst}\n<|im_end|>\n<|im_start|> user\n{inp}\n<|im_end|>\n<|im_start|> assistant\n{out}\n<|im_end|>"
        texts.append(text)
    return {"text": texts}

formatted_dataset = dataset.map(format_dataset, batched=True)

training_args = SFTConfig(
    output_dir="./local_ouput",
    dataset_text_field="text",
    max_length=512,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=8,
    fp16=False,
    bf16=False,
    logging_steps=1,
    save_strategy="epoch"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=formatted_dataset["train"],
    peft_config=peft_config,
    args=training_args
)

trainer.train()

adapter_path = "./student_advisor_adapter"
trainer.model.save_pretrained(adapter_path)
tokenizer.save_pretrained(adapter_path)

print("Training completed and adapter saved.")
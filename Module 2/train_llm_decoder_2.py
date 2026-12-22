from datasets import load_dataset
from transformers import (
    DataCollatorForLanguageModeling,
    GPT2Config,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    Trainer,
    TrainingArguments,
)

MAX_SAMPLES = 30000
MAX_LEN = 160
SEED = 42
MODEL_DIR = "./llm_decoder_model_opc_balanced"

print("Loading Dataset...")
raw_dataset = load_dataset(
    "OpenCoder-LLM/opc-sft-stage2",
    "educational_instruct",
    split="train",
)

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token


def format_single_string(example):
    question = (example.get("instruction") or "").strip()
    answer = (example.get("output") or example.get("code") or "").strip()
    return {
        "question": question,
        "answer": answer,
        "text": f"Prompt: {question}\nResponse: {answer}{tokenizer.eos_token}",
    }


formatted_dataset = (
    raw_dataset.map(format_single_string, remove_columns=raw_dataset.column_names)
    .filter(lambda x: len(x["question"]) > 5 and len(x["answer"]) > 20)
    .map(lambda x: {"text": x["text"]}, remove_columns=["question", "answer"])
    .shuffle(seed=SEED)
)

num_samples = min(MAX_SAMPLES, len(formatted_dataset))
selected_dataset = formatted_dataset.select(range(num_samples))

config = GPT2Config(
    vocab_size=len(tokenizer),
    n_positions=MAX_LEN,
    n_embd=192,
    n_layer=4,
    n_head=4,
    n_inner=768,
    bos_token_id=tokenizer.eos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
)
model = GPT2LMHeadModel(config)


def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length",
    )


tokenized_dataset = selected_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
)

training_args = TrainingArguments(
    output_dir=MODEL_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    learning_rate=4e-4,
    lr_scheduler_type="cosine",
    warmup_steps=150,
    weight_decay=0.01,
    save_steps=500,
    save_total_limit=2,
    logging_steps=50,
    fp16=False,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

trainer.train()

model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
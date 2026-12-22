import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_path = "./student_advisor_adapter"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(adapter_path)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map="auto",
    dtype=torch.float16,
)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

instruction = "You are an academic advisor for CSE II Year. Analyze the target student against the class database and output the assessment in strict raw JSON without markdown formatting."

tests = [
    (
        "Alice Smith (should be rank 1)",
        "Target Student: Alice Smith. Database: [{'student_name': 'Alice Smith', 'grades': [{'course_name': 'Data Structures', 'marks_obtained': 88, 'max_marks': 100}]}, {'student_name': 'Bob Jones', 'grades': [{'course_name': 'Data Structures', 'marks_obtained': 62, 'max_marks': 100}]}]",
    ),
    (
        "Bob Jones (should be rank 2)",
        "Target Student: Bob Jones. Database: [{'student_name': 'Alice Smith', 'grades': [{'course_name': 'Data Structures', 'marks_obtained': 88, 'max_marks': 100}]}, {'student_name': 'Bob Jones', 'grades': [{'course_name': 'Data Structures', 'marks_obtained': 62, 'max_marks': 100}]}]",
    ),
]

for label, inp in tests:
    prompt = f"<|im_start|> system\n{instruction}\n<|im_end|>\n<|im_start|> user\n{inp}\n<|im_end|>\n<|im_start|> assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
        )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print(f"\n=== {label} ===")
    print(response)
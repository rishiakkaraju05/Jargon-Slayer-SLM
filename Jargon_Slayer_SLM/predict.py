
import torch
import json
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = "./jargon_slayer_adapter"

SYSTEM_PROMPT = """
You are a textile business message extraction assistant.

Extract information from the user's message and return a valid JSON object.

The JSON must contain exactly these six keys:
- item: string or null
- quantity: number or null
- unit: string or null
- color: string or null
- intent: string
- delivery_date: string or null

Allowed intents:
place_order, price_check, stock_check, delivery_status, cancel_order

Rules:
1. Use null when information is not provided.
2. Never guess missing information.
3. Normalize quantity units to meter, kg, or roll when identifiable.
4. Keep relative delivery dates as written, such as tomorrow.
5. Return JSON only. Do not include explanations or markdown.
"""

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map="auto"
)

model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()


def predict(message):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = output[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True)

    return response


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--message", required=True)
    args = parser.parse_args()

    result = predict(args.message)
    print(result)

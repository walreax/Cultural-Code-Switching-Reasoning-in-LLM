
from dotenv import load_dotenv
import os
from huggingface_hub import login

load_dotenv()

hf_token = os.getenv("HF_TOKEN")


login(token=hf_token)

import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
import ast


MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
# Examples:
# "google/gemma-2b-it"
# "Qwen/Qwen2.5-3B-Instruct"
# "mistralai/Mistral-7B-Instruct-v0.2"
# "meta-llama/Llama-3.2-3B-Instruct"


device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "left"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    device_map="auto"
).eval()

print("Model loaded:", MODEL_NAME)


FILE_PATH = "output_files/cloudflare_codemixed_dataset (1).csv"

df = pd.read_csv(FILE_PATH)

df["question"] = df["question"].astype(str)
df["answer"] = df["answer"].astype(str)

# parse options safely
def parse_options(opt):
    try:
        return ast.literal_eval(opt)
    except:
        return [x.strip() for x in str(opt).split(",")]

df["options"] = df["options"].apply(parse_options)

# limit for speed (change if needed)
df = df.head(500)

questions = df["question"].tolist()
answers = df["answer"].tolist()
options_list = df["options"].tolist()

# ==============================
# PROMPT FUNCTION
# ==============================
def prompt_fn(q, opts):
    opts_str = "\n".join([f"- {o}" for o in opts])
    return f"""Select the correct answer from options.

Question: {q}

Options:
{opts_str}

Answer:"""

# ==============================
# CLEAN OUTPUT
# ==============================
def clean_output(text):
    for tag in ["Answer:", "Final Answer:", "Explanation:"]:
        if tag in text:
            text = text.split(tag)[-1]
    text = text.strip().split("\n")[0]
    if "." in text:
        text = text.split(".")[0]
    return text.strip()

# ==============================
# GENERATION
# ==============================
def generate_batch(prompts):

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return [clean_output(d) for d in decoded]

# ==============================
# RUN INFERENCE
# ==============================
BATCH_SIZE = 8
preds = []

for i in tqdm(range(0, len(questions), BATCH_SIZE)):
    batch_q = questions[i:i+BATCH_SIZE]
    batch_opts = options_list[i:i+BATCH_SIZE]

    prompts = [prompt_fn(q, o) for q, o in zip(batch_q, batch_opts)]
    preds.extend(generate_batch(prompts))

# ==============================
# ACCURACY
# ==============================
def normalize(x):
    return str(x).lower().replace("_", " ").strip()

def match(pred, gt, opts):

    pred_n = normalize(pred)

    # exact match
    for o in opts:
        if normalize(o) == pred_n:
            return normalize(o) == normalize(gt)

    # partial match
    for o in opts:
        if normalize(o) in pred_n or pred_n in normalize(o):
            return normalize(o) == normalize(gt)

    return False

correct = 0

for p, g, o in zip(preds, answers, options_list):
    if match(p, g, o):
        correct += 1

accuracy = correct / len(answers)

# ==============================
# OUTPUT
# ==============================
print("\n==============================")
print("Model:", MODEL_NAME)
print("Samples:", len(answers))
print("Correct:", correct)
print("Accuracy:", round(accuracy * 100, 2), "%")
print("==============================")
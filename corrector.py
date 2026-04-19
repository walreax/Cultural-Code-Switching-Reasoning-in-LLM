# ==============================
# IMPORTS
# ==============================
import pandas as pd
from tqdm import tqdm
import requests
from concurrent.futures import ThreadPoolExecutor

# ==============================
# CONFIG
# ==============================
INPUT_FILE = "final_batched_robust.csv"
OUTPUT_FILE = "modified_questions.csv"

MODEL = "phi:latest"
OLLAMA_URL = "http://localhost:11434/api/generate"

MAX_WORKERS = 4  # increase if CPU strong

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv(INPUT_FILE)

df["mix_1"] = df["mix_1"].astype(str)
questions = df["mix_1"].tolist()

print("Total mix_1s:", len(questions))

# ==============================
# CLEAN FUNCTION
# ==============================
def clean_output(text, original):

    text = text.strip()

    if "Explanation" in text:
        text = text.split("Explanation")[0]

    if "\n" in text:
        text = text.split("\n")[0]

    if "." in text:
        text = text.split(".")[0]

    # remove labels
    for bad in ["Output:", "Answer:", "Code:", "Result:"]:
        if bad in text:
            text = text.split(bad)[-1]

    text = text.strip()

    if len(text) < 3:
        return original

    return text

# ==============================
# MODEL CALL
# ==============================
def generate_one(text):

    prompt = f"""
Rewrite into a clean code-mixed sentence (Latin script).

Rules:
- ONLY one sentence
- NO explanation
- NO labels
- Keep entity names unchanged
- Keep natural style

Sentence:
{text}
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        result = response.json()["response"]
    except:
        return text

    return clean_output(result, text)

# ==============================
# PARALLEL RUN
# ==============================
with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    modified = list(tqdm(executor.map(generate_one, questions), total=len(questions)))

# ==============================
# SAVE
# ==============================
df["modified_question"] = modified

df.to_csv(OUTPUT_FILE, index=False)

print("✅ Saved:", OUTPUT_FILE)
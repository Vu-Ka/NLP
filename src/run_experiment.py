import pandas as pd
import time
import re
import os
import sys

from openai import OpenAI

# =========================================================
# UTF-8 FIX
# =========================================================

sys.stdout.reconfigure(encoding="utf-8")

# =========================================================
# CONFIG
# =========================================================

# DÁN OPENROUTER API KEY VÀO ĐÂY
OPENROUTER_API_KEY = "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"

# DATASET
DATASET_PATH = "data/sample_reasoning_dataset.csv"

# PROMPTS
BASELINE_PROMPT_PATH = "prompts/baseline_prompt.txt"
COT_PROMPT_PATH = "prompts/cot_prompt.txt"
REFLECTION_PROMPT_PATH = "prompts/self_reflection_prompt.txt"

# OUTPUT FILES
BASELINE_OUTPUT = "results/baseline_results.csv"
COT_OUTPUT = "results/cot_results.csv"
REFLECTION_OUTPUT = "results/self_reflection_results.csv"

# TEST SAMPLES
NUM_SAMPLES = 5


# FREE MODEL
MODEL_NAME = "inclusionai/ring-2.6-1t:free"

# =========================================================
# OPENROUTER CLIENT
# =========================================================

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

# =========================================================
# LOAD DATASET
# =========================================================

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

df = df.head(NUM_SAMPLES)

print(f"Loaded {len(df)} samples")

# =========================================================
# LOAD PROMPTS
# =========================================================

def load_prompt(path):

    with open(path, "r", encoding="utf-8") as f:
        return f.read()

baseline_prompt_template = load_prompt(
    BASELINE_PROMPT_PATH
)

cot_prompt_template = load_prompt(
    COT_PROMPT_PATH
)

reflection_prompt_template = load_prompt(
    REFLECTION_PROMPT_PATH
)

# =========================================================
# EXTRACT FINAL ANSWER
# =========================================================

def extract_final_answer(text):

    # tránh NoneType
    if text is None:
        return "ERROR"

    text = str(text)

    pattern = r"Final Answer:(.*)"

    match = re.search(
        pattern,
        text,
        re.DOTALL | re.IGNORECASE
    )

    if match:
        return match.group(1).strip()

    return text.strip()

# =========================================================
# GENERATE RESPONSE
# =========================================================

def generate_response(prompt):

    try:

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.7,
            max_tokens=1024
        )

        output = response.choices[0].message.content

        if output is None:
            output = "ERROR"

        print("\n=========== FULL RESPONSE ===========")
        print(output)
        print("=====================================\n")

        return output

    except Exception as e:

        print("\n=========== API ERROR ===========")
        print(e)
        print("=================================\n")

        return "ERROR"

# =========================================================
# RUN METHOD
# =========================================================

def run_method(
    method_name,
    prompt_template,
    output_path
):

    print(f"\nRunning method: {method_name}")

    results = []

    for index, row in df.iterrows():

        print(f"\nProcessing sample {index + 1}/{len(df)}")

        context = str(row.get("context", ""))
        question = str(row.get("question", ""))
        ground_truth = str(row.get("answer", ""))

        # FILL PROMPT
        prompt = prompt_template.format(
            context=context,
            question=question
        )

        print("\nSending prompt to model...")

        start_time = time.time()

        raw_response = generate_response(prompt)

        end_time = time.time()

        latency = round(end_time - start_time, 2)

        prediction = extract_final_answer(
            raw_response
        )

        print("\nPrediction:")
        print(prediction)

        result = {
            "id": row["id"],
            "dataset": row["dataset"],
            "type": row["type"],
            "question": question,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "raw_response": raw_response,
            "latency_seconds": latency,
            "method": method_name
        }

        results.append(result)

        # tránh spam request
        time.sleep(2)

    # =====================================================
    # SAVE RESULTS
    # =====================================================

    results_df = pd.DataFrame(results)

    os.makedirs("results", exist_ok=True)

    results_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nSaved results to:")
    print(output_path)

# =========================================================
# RUN BASELINE
# =========================================================

run_method(
    "baseline",
    baseline_prompt_template,
    BASELINE_OUTPUT
)

# =========================================================
# RUN COT
# =========================================================

run_method(
    "cot",
    cot_prompt_template,
    COT_OUTPUT
)

# =========================================================
# RUN SELF-REFLECTION
# =========================================================

run_method(
    "self_reflection",
    reflection_prompt_template,
    REFLECTION_OUTPUT
)

# =========================================================
# FINISHED
# =========================================================

print("\n===================================")
print("ALL EXPERIMENTS COMPLETED")
print("===================================")
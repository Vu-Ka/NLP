import pandas as pd
import os

# =====================================================
# FILE PATHS
# =====================================================

BASELINE_PATH = "results/baseline_results.csv"
COT_PATH = "results/cot_results.csv"
REFLECTION_PATH = "results/self_reflection_results.csv"

OUTPUT_PATH = "results/metrics.csv"

# =====================================================
# LOAD RESULTS
# =====================================================

baseline_df = pd.read_csv(BASELINE_PATH)
cot_df = pd.read_csv(COT_PATH)
reflection_df = pd.read_csv(REFLECTION_PATH)

# =====================================================
# SIMPLE ACCURACY FUNCTION
# =====================================================

def calculate_accuracy(df):

    correct = 0

    total = len(df)

    for _, row in df.iterrows():

        prediction = str(row["prediction"]).lower().strip()
        ground_truth = str(row["ground_truth"]).lower().strip()

        # remove punctuation đơn giản
        for ch in [".", ",", ":", ";", "!", "?"]:
            prediction = prediction.replace(ch, "")
            ground_truth = ground_truth.replace(ch, "")

        # check keyword overlap
        gt_words = set(ground_truth.split())

        pred_words = set(prediction.split())

        overlap = len(
            gt_words.intersection(pred_words)
        )

        similarity = overlap / max(len(gt_words), 1)

        # nếu overlap >= 50% thì xem là đúng
        if similarity >= 0.5:
            correct += 1

    accuracy = correct / total

    return round(accuracy * 100, 2)

# =====================================================
# CALCULATE METRICS
# =====================================================

baseline_acc = calculate_accuracy(baseline_df)

cot_acc = calculate_accuracy(cot_df)

reflection_acc = calculate_accuracy(reflection_df)

# =====================================================
# CREATE METRICS TABLE
# =====================================================

metrics = pd.DataFrame([
    {
        "method": "baseline",
        "accuracy": baseline_acc
    },
    {
        "method": "cot",
        "accuracy": cot_acc
    },
    {
        "method": "self_reflection",
        "accuracy": reflection_acc
    }
])

# =====================================================
# SAVE METRICS
# =====================================================

metrics.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\n=========== METRICS ===========")
print(metrics)
print("================================")

print(f"\nSaved metrics to:")
print(OUTPUT_PATH)
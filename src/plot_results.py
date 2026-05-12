import pandas as pd
import matplotlib.pyplot as plt
import os

# =====================================================
# LOAD METRICS
# =====================================================

metrics_path = "results/metrics.csv"

df = pd.read_csv(metrics_path)

print(df)

# =====================================================
# CREATE CHART FOLDER
# =====================================================

os.makedirs(
    "results/charts",
    exist_ok=True
)

# =====================================================
# PLOT ACCURACY BAR CHART
# =====================================================

methods = df["method"]

accuracies = df["accuracy"]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    methods,
    accuracies
)

# labels
plt.title(
    "Accuracy Comparison"
)

plt.xlabel(
    "Prompting Method"
)

plt.ylabel(
    "Accuracy (%)"
)

plt.ylim(0, 100)

# show values on top
for bar in bars:

    yval = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        yval + 1,
        f"{yval}%",
        ha='center'
    )

# =====================================================
# SAVE CHART
# =====================================================

chart_path = "results/charts/accuracy_chart.png"

plt.savefig(
    chart_path,
    bbox_inches="tight"
)

print("\nChart saved to:")
print(chart_path)

# =====================================================
# SHOW CHART
# =====================================================

plt.show()
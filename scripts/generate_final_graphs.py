import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


RESULTS_DIR = Path("results/final_evaluation")

TRAIN_DIR = Path("results/full_training")

TUNING_DIR = Path("results/half_life_tuning")

GRAPH_DIR = Path("results/graphs")

GRAPH_DIR.mkdir(parents=True, exist_ok=True)


MODES = ["none", "global", "student", "skill"]

LABELS = [
    "No Forgetting",
    "Global",
    "Student-specific",
    "Skill-specific"
]

COLORS = [
    "#64748b",
    "#2563eb",
    "#16a34a",
    "#ea580c"
]


def save_graph(filename):

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graph saved:", filename)


# 1. Final test AUC comparison

test = pd.read_csv(
    RESULTS_DIR / "final_test_results.csv"
).set_index("Model").loc[MODES]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    LABELS,
    test["AUC"],
    color=COLORS
)

plt.bar_label(
    bars,
    fmt="%.6f",
    padding=4
)

plt.ylim(0, 0.8)

plt.ylabel("AUC")

plt.title("Final Test AUC Comparison")

save_graph("01_test_auc.png")


# 2. Final test accuracy comparison

plt.figure(figsize=(9, 6))

bars = plt.bar(
    LABELS,
    test["Accuracy"] * 100,
    color=COLORS
)

plt.bar_label(
    bars,
    fmt="%.4f%%",
    padding=4
)

plt.ylim(0, 85)

plt.ylabel("Accuracy (%)")

plt.title("Final Test Accuracy Comparison")

save_graph("02_test_accuracy.png")


# 3. Final test RMSE comparison

plt.figure(figsize=(9, 6))

bars = plt.bar(
    LABELS,
    test["RMSE"],
    color=COLORS
)

plt.bar_label(
    bars,
    fmt="%.6f",
    padding=4
)

plt.ylim(0, 0.55)

plt.ylabel("RMSE")

plt.title("Final Test RMSE Comparison")

save_graph("03_test_rmse.png")


# 4. Final test Log Loss comparison

plt.figure(figsize=(9, 6))

bars = plt.bar(
    LABELS,
    test["Log Loss"],
    color=COLORS
)

plt.bar_label(
    bars,
    fmt="%.6f",
    padding=4
)

plt.ylim(0, 0.7)

plt.ylabel("Log Loss")

plt.title("Final Test Log Loss Comparison")

save_graph("04_test_log_loss.png")


# 5. Training loss across epochs

history = pd.read_csv(
    TRAIN_DIR / "training_history.csv"
)

plt.figure(figsize=(9, 6))

for mode, label, color in zip(
    MODES, LABELS, COLORS
):

    df = history[history["Model"] == mode]

    plt.plot(
        df["Epoch"],
        df["Training Loss"],
        marker="o",
        label=label,
        color=color
    )

plt.xlabel("Epoch")

plt.ylabel("Training Loss")

plt.title("Training Loss Across Epochs")

plt.legend()

plt.grid(alpha=0.3)

save_graph("05_training_loss.png")


# 6. Validation loss across epochs

plt.figure(figsize=(9, 6))

for mode, label, color in zip(
    MODES, LABELS, COLORS
):

    df = history[history["Model"] == mode]

    plt.plot(
        df["Epoch"],
        df["Log Loss"],
        marker="o",
        label=label,
        color=color
    )

plt.xlabel("Epoch")

plt.ylabel("Validation Log Loss")

plt.title("Validation Loss and Early Stopping")

plt.axvline(
    x=2,
    linestyle="--",
    color="black",
    label="Best checkpoint"
)

plt.legend()

plt.grid(alpha=0.3)

save_graph("06_validation_loss.png")


# 7. Half-life tuning comparison

tuning = pd.read_csv(
    TUNING_DIR / "final_comparison.csv"
)

plt.figure(figsize=(9, 6))

for mode, label, color in zip(
    MODES[1:],
    LABELS[1:],
    COLORS[1:]
):

    df = tuning[
        tuning["Model"] == mode
    ].copy()

    df["Half Life"] = pd.to_numeric(
        df["Half Life"]
    )

    df = df.sort_values("Half Life")

    plt.plot(
        df["Half Life"],
        df["AUC"],
        marker="o",
        label=label,
        color=color
    )

baseline_auc = tuning.loc[
    tuning["Model"] == "none",
    "AUC"
].iloc[0]

plt.axhline(
    baseline_auc,
    linestyle="--",
    color=COLORS[0],
    label="No Forgetting"
)

plt.xticks([24, 72, 168, 720])

plt.xlabel("Initial Half-life (hours)")

plt.ylabel("Validation AUC")

plt.title("Half-life Tuning Experiments")

plt.legend()

plt.grid(alpha=0.3)

save_graph("07_half_life_tuning.png")


# 8. AUC comparison by time gap

gap = pd.read_csv(
    RESULTS_DIR / "gap_auc_comparison.csv",
    index_col=0
)

gap = gap[MODES]

gap.columns = LABELS

gap.plot(
    kind="bar",
    figsize=(13, 7),
    color=COLORS
)

plt.ylabel("AUC")

plt.xlabel("Time Gap")

plt.title("AUC Comparison by Time Gap")

plt.xticks(rotation=25)

plt.legend()

save_graph("08_gap_auc_comparison.png")


# 9. AUC improvement heatmap

improvement = pd.read_csv(
    RESULTS_DIR / "gap_auc_improvement.csv",
    index_col=0
)

improvement = improvement[
    ["global", "student", "skill"]
]

values = improvement.to_numpy()

limit = np.nanmax(np.abs(values))

plt.figure(figsize=(9, 6))

plt.imshow(
    values,
    cmap="RdYlGn",
    aspect="auto",
    vmin=-limit,
    vmax=limit
)

plt.colorbar(label="AUC Change")

plt.xticks(
    range(3),
    LABELS[1:]
)

plt.yticks(
    range(len(improvement)),
    improvement.index
)

for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        plt.text(
            j,
            i,
            f"{values[i, j]:+.6f}",
            ha="center",
            va="center",
            fontsize=9
        )

plt.title("AUC Improvement Over Baseline")

save_graph("09_gap_improvement_heatmap.png")


# 10. Learned forgetting curves

global_df = pd.read_csv(
    RESULTS_DIR / "global_parameters.csv"
)

skill_df = pd.read_csv(
    RESULTS_DIR / "skill_parameters.csv"
)

student_df = pd.read_csv(
    RESULTS_DIR / "student_history_parameters.csv"
)

initial_rate = np.log(2) / 720

global_rate = global_df[
    "Learned Rate"
].iloc[0]

skill_rate = skill_df[
    "Forgetting Rate"
].median()

student_rate = student_df[
    "Forgetting Rate"
].median()

days = np.linspace(0, 180, 500)

plt.figure(figsize=(10, 6))

rates = [
    initial_rate,
    global_rate,
    student_rate,
    skill_rate
]

curve_labels = [
    "Initial Configuration",
    "Learned Global",
    "Median Student-history Rate",
    "Median Skill Rate"
]

for rate, label, color in zip(
    rates, curve_labels, COLORS
):

    retention = np.exp(
        -rate * days * 24
    )

    plt.plot(
        days,
        retention,
        label=label,
        color=color,
        linewidth=2
    )

plt.xlabel("Time Gap (days)")

plt.ylabel("Decay Factor")

plt.title("Initial and Learned Forgetting Curves")

plt.legend()

plt.grid(alpha=0.3)

save_graph("10_forgetting_curves.png")


# 11. Skill-specific half-life distribution

plt.figure(figsize=(9, 6))

plt.hist(
    skill_df["Half Life Days"],
    bins=25,
    color=COLORS[3],
    edgecolor="black"
)

plt.axvline(
    30,
    linestyle="--",
    color="black",
    label="Initial Half-life"
)

plt.xlabel("Learned Half-life (days)")

plt.ylabel("Number of Skills")

plt.title("Skill-specific Half-life Distribution")

plt.legend()

save_graph("11_skill_half_life_distribution.png")


# 12. Student-history forgetting rate distribution

plt.figure(figsize=(9, 6))

rates = student_df["Forgetting Rate"]

rates = rates[rates > 0]

plt.hist(
    np.log10(rates),
    bins=40,
    color=COLORS[2],
    edgecolor="black"
)

plt.axvline(
    np.log10(initial_rate),
    linestyle="--",
    color="black",
    label="Initial Rate"
)

plt.xlabel("Log10 Forgetting Rate (per hour)")

plt.ylabel("Number of Interaction Histories")

plt.title("Student-history Forgetting Rate Distribution")

plt.legend()

save_graph("12_student_rate_distribution.png")


# 13. Confusion matrices

fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 9)
)

for ax, mode, label in zip(
    axes.flatten(),
    MODES,
    LABELS
):

    row = test.loc[mode]

    matrix = np.array([
        [
            row["True Negatives"],
            row["False Positives"]
        ],
        [
            row["False Negatives"],
            row["True Positives"]
        ]
    ], dtype=int)

    ax.imshow(matrix, cmap="Blues")

    for i in range(2):

        for j in range(2):

            ax.text(
                j, i,
                f"{matrix[i, j]:,}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > matrix.max() / 2
                    else "black"
                )
            )

    ax.set_xticks([0, 1])

    ax.set_yticks([0, 1])

    ax.set_xticklabels(
        ["Incorrect", "Correct"]
    )

    ax.set_yticklabels(
        ["Incorrect", "Correct"]
    )

    ax.set_xlabel("Predicted")

    ax.set_ylabel("Actual")

    ax.set_title(label)

fig.suptitle("Final Test Confusion Matrices")

save_graph("13_confusion_matrices.png")


print("\nAll 13 graphs generated successfully!")

print("Graphs saved to:", GRAPH_DIR)
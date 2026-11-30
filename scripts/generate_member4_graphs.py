
import pandas as pd
import matplotlib

# Use non-interactive backend for saving images
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path


# --------------------------------
# DIRECTORIES
# --------------------------------

RESULTS_DIR = Path("results/member4")

GRAPH_DIR = RESULTS_DIR / "graphs"

GRAPH_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------
# SAVE GRAPH
# --------------------------------

def save_graph(fig, filename):

    output_path = GRAPH_DIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    if output_path.exists():

        print(f"Saved successfully: {output_path.resolve()}")

    else:

        print(f"ERROR: Could not save {filename}")


# --------------------------------
# LOAD CSV
# --------------------------------

def load_csv(filename, required_columns):

    path = RESULTS_DIR / filename

    if not path.exists():

        raise FileNotFoundError(
            f"Missing input file: {path.resolve()}"
        )

    df = pd.read_csv(path)

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in {filename}: {missing}"
        )

    if df.empty:

        raise ValueError(
            f"{filename} is empty."
        )

    return df


# --------------------------------
# GRAPH 1: MODEL AUC COMPARISON
# --------------------------------

def graph_auc():

    df = load_csv(
        "model_summary.csv",
        ["Model", "AUC"]
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        df["Model"],
        df["AUC"]
    )

    ax.set_title("AUC Comparison of DKT Models")
    ax.set_xlabel("Model")
    ax.set_ylabel("AUC")

    fig.tight_layout()

    save_graph(fig, "auc.png")


# --------------------------------
# GRAPH 2: ACCURACY COMPARISON
# --------------------------------

def graph_accuracy():

    df = load_csv(
        "model_summary.csv",
        ["Model", "Accuracy"]
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        df["Model"],
        df["Accuracy"]
    )

    ax.set_title("Accuracy Comparison of DKT Models")
    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy")

    fig.tight_layout()

    save_graph(fig, "accuracy.png")


# --------------------------------
# GRAPH 3: BOOTSTRAP CONFIDENCE INTERVAL
# --------------------------------

def graph_confidence_intervals():

    df = load_csv(
        "statistical_tests.csv",
        [
            "Metric",
            "Comparison",
            "Mean Difference",
            "CI Lower",
            "CI Upper"
        ]
    )

    df = df[df["Metric"] == "AUC"].copy()

    df = df.dropna(
        subset=[
            "Mean Difference",
            "CI Lower",
            "CI Upper"
        ]
    )

    if df.empty:

        raise ValueError(
            "No valid AUC confidence interval data found."
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    x = range(len(df))

    means = df["Mean Difference"].to_numpy()

    lower = means - df["CI Lower"].to_numpy()

    upper = df["CI Upper"].to_numpy() - means

    # Error bar lengths must be non-negative
    if (lower < 0).any() or (upper < 0).any():

        raise ValueError(
            "Invalid confidence interval values."
        )

    ax.errorbar(
        x,
        means,
        yerr=[lower, upper],
        fmt="o",
        capsize=5
    )

    ax.axhline(
        0,
        linestyle="--"
    )

    ax.set_xticks(
        list(x),
        df["Comparison"],
        rotation=15
    )

    ax.set_title(
        "AUC Difference with 95% Bootstrap CI"
    )

    ax.set_ylabel(
        "AUC Difference vs Baseline"
    )

    fig.tight_layout()

    save_graph(
        fig,
        "auc_confidence.png"
    )


# --------------------------------
# GRAPH 4: ROBUSTNESS COMPARISON
# --------------------------------

def graph_robustness():

    df = load_csv(
        "robustness_results.csv",
        ["Gap Category", "Model", "AUC"]
    )

    pivot = df.pivot(
        index="Gap Category",
        columns="Model",
        values="AUC"
    )

    if pivot.empty:

        raise ValueError(
            "No robustness data available."
        )

    fig, ax = plt.subplots(figsize=(11, 6))

    pivot.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        "Model Robustness Across Time Gaps"
    )

    ax.set_xlabel("Time Gap")

    ax.set_ylabel("AUC")

    ax.tick_params(
        axis="x",
        rotation=25
    )

    fig.tight_layout()

    save_graph(
        fig,
        "robustness.png"
    )


# --------------------------------
# MAIN
# --------------------------------

def main():

    print("\n========== MEMBER 4 GRAPH GENERATION ==========")

    print("Current working directory:")
    print(Path.cwd().resolve())

    print("\nGraph output directory:")
    print(GRAPH_DIR.resolve())

    graph_functions = [
        ("AUC Comparison", graph_auc),
        ("Accuracy Comparison", graph_accuracy),
        ("Confidence Interval", graph_confidence_intervals),
        ("Robustness Comparison", graph_robustness)
    ]

    successful = 0

    for name, function in graph_functions:

        print(f"\nGenerating {name}...")

        try:

            function()

            successful += 1

        except Exception as error:

            print(f"FAILED: {name}")
            print(f"Reason: {error}")

    print("\n========== GENERATION SUMMARY ==========")

    print(f"Graphs successfully generated: {successful}/4")

    print("Output folder:", GRAPH_DIR.resolve())


if __name__ == "__main__":

    main()

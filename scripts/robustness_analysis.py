
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    mean_squared_error
)


# Input and output directories
PREDICTION_DIR = Path("results/final_evaluation")
OUTPUT_DIR = Path("results/member4")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# Four DKT models
MODELS = [
    "none",
    "global",
    "student",
    "skill"
]


# Calculate performance metrics
def calculate_metrics(df):

    y_true = df["actual_correct"].to_numpy()

    y_prob = df["predicted_probability"].to_numpy()

    y_pred = (y_prob >= 0.5).astype(int)

    auc = (
        roc_auc_score(y_true, y_prob)
        if len(np.unique(y_true)) == 2
        else np.nan
    )

    return {
        "Samples": len(df),

        "AUC": auc,

        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_prob)
        )
    }


# Load prediction files
def load_data():

    all_data = []

    for model in MODELS:

        path = (
            PREDICTION_DIR /
            f"predictions_{model}.csv"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Missing {path}. "
                "Run scripts/evaluate_full.py first."
            )

        df = pd.read_csv(path)

        df["Model"] = model

        all_data.append(df)

    return all_data


# Assign time-gap categories
def assign_gap_category(df):

    df = df.copy()

    # Convert time gap into numeric values
    df["time_gap_minutes"] = pd.to_numeric(
        df["time_gap_minutes"],
        errors="coerce"
    )

    # Convert seen_before into boolean
    seen = (
        df["seen_before"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    # Create time-gap categories
    df["Gap Category"] = pd.cut(
        df["time_gap_minutes"],
        bins=[
            -np.inf,
            60,
            1440,
            10080,
            43200,
            np.inf
        ],
        labels=[
            "0-1 hour",
            "1-24 hours",
            "1-7 days",
            "7-30 days",
            "Above 30 days"
        ]
    ).astype("object")

    # Mark unseen skills
    df.loc[
        ~seen,
        "Gap Category"
    ] = "Unseen skill"

    # Handle missing or invalid time gaps
    df["Gap Category"] = (
        df["Gap Category"]
        .fillna("Unknown")
    )

    return df


# Main robustness analysis
def main():

    all_data = load_data()

    results = []

    for df in all_data:

        df = assign_gap_category(df)

        model_name = df["Model"].iloc[0]

        for category, group in df.groupby(
            "Gap Category",
            observed=True
        ):

            metrics = calculate_metrics(group)

            results.append({

                "Model": model_name,

                "Gap Category": str(category),

                **metrics
            })

    # Create result DataFrame
    result_df = pd.DataFrame(results)

    # Save CSV output
    output_file = (
        OUTPUT_DIR / "robustness_results.csv"
    )

    result_df.to_csv(
        output_file,
        index=False
    )

    # Display results
    print("\n========== ROBUSTNESS ANALYSIS ==========")

    print(
        result_df.to_string(index=False)
    )

    print("\nResults saved successfully!")
    print(f"Output file: {output_file}")


if __name__ == "__main__":

    main()

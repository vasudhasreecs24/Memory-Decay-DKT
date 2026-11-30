import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    mean_squared_error
)


# --------------------------------
# CONFIGURATION
# --------------------------------

RESULTS_DIR = Path("results/member4")

PREDICTION_DIR = Path("results/final_evaluation")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODELS = [
    "none",
    "global",
    "student",
    "skill"
]

BOOTSTRAP_ITERATIONS = 500

RANDOM_SEED = 42


# --------------------------------
# LOAD MODEL PREDICTIONS
# --------------------------------

def load_predictions():

    predictions = {}

    for model in MODELS:

        path = (
            PREDICTION_DIR /
            f"predictions_{model}.csv"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Missing file: {path}\n"
                "Run scripts/evaluate_full.py first."
            )

        df = pd.read_csv(path)

        predictions[model] = df

        print(
            f"Loaded {model}: {len(df)} samples"
        )

    return predictions


# --------------------------------
# CHECK SAMPLE ALIGNMENT
# --------------------------------

def validate_predictions(predictions):

    reference = predictions["none"]

    columns = [
        "student_id",
        "skill_id",
        "time_gap_minutes",
        "seen_before",
        "actual_correct"
    ]

    for model, df in predictions.items():

        if len(df) != len(reference):

            raise ValueError(
                f"Sample count mismatch: {model}"
            )

        if not reference[columns].equals(
            df[columns]
        ):

            raise ValueError(
                f"Test samples are not aligned: {model}"
            )

    print("\nAll model predictions are aligned.")


# --------------------------------
# CALCULATE METRICS
# --------------------------------

def calculate_metrics(y_true, y_prob):

    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "AUC": roc_auc_score(
            y_true, y_prob
        ),

        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_true, y_prob
            )
        )
    }


# --------------------------------
# BOOTSTRAP BY STUDENT
# --------------------------------

def bootstrap_comparison(
    reference,
    comparison,
    iterations=BOOTSTRAP_ITERATIONS
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    student_ids = reference[
        "student_id"
    ].unique()

    grouped = {
        student: np.flatnonzero(
            reference["student_id"].to_numpy()
            == student
        )
        for student in student_ids
    }

    differences = {
        "AUC": [],
        "Accuracy": [],
        "RMSE": []
    }

    y_ref = reference[
        "predicted_probability"
    ].to_numpy()

    y_comp = comparison[
        "predicted_probability"
    ].to_numpy()

    y_true = reference[
        "actual_correct"
    ].to_numpy()

    for _ in range(iterations):

        sampled_students = rng.choice(
            student_ids,
            size=len(student_ids),
            replace=True
        )

        indices = np.concatenate([
            grouped[student]
            for student in sampled_students
        ])

        ref_metrics = calculate_metrics(
            y_true[indices],
            y_ref[indices]
        )

        comp_metrics = calculate_metrics(
            y_true[indices],
            y_comp[indices]
        )

        for metric in differences:

            differences[metric].append(
                comp_metrics[metric]
                - ref_metrics[metric]
            )

    return differences


# --------------------------------
# MAIN ANALYSIS
# --------------------------------

def main():

    predictions = load_predictions()

    validate_predictions(predictions)

    baseline = predictions["none"]

    results = []

    for model in MODELS:

        df = predictions[model]

        metrics = calculate_metrics(
            df["actual_correct"].to_numpy(),
            df["predicted_probability"].to_numpy()
        )

        results.append({
            "Model": model,
            **metrics
        })

    summary = pd.DataFrame(results)

    summary.to_csv(
        RESULTS_DIR / "model_summary.csv",
        index=False
    )

    print("\nMODEL PERFORMANCE")

    print(
        summary.to_string(index=False)
    )

    # Compare each forgetting model
    # against the baseline DKT.

    statistical_results = []

    for model in MODELS[1:]:

        differences = bootstrap_comparison(
            baseline,
            predictions[model]
        )

        for metric, values in differences.items():

            lower, upper = np.percentile(
                values,
                [2.5, 97.5]
            )

            statistical_results.append({

                "Comparison": f"{model} vs none",

                "Metric": metric,

                "Mean Difference": np.mean(
                    values
                ),

                "CI Lower": lower,

                "CI Upper": upper,

                "Bootstrap Iterations":
                    BOOTSTRAP_ITERATIONS
            })

    statistical_df = pd.DataFrame(
        statistical_results
    )

    statistical_df.to_csv(
        RESULTS_DIR / "statistical_tests.csv",
        index=False
    )

    print("\nBOOTSTRAP CONFIDENCE INTERVALS")

    print(
        statistical_df.to_string(index=False)
    )

    print("\nStatistical analysis completed.")

    print("Results saved in:", RESULTS_DIR)


if __name__ == "__main__":

    main()
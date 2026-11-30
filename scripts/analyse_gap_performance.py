import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    mean_squared_error,
    log_loss,
    balanced_accuracy_score
)


RESULTS_DIR = Path("results/final_evaluation")

MODES = ["none", "global", "student", "skill"]

CATEGORIES = [
    "Unseen skill",
    "0-1 hour",
    "1-24 hours",
    "1-7 days",
    "7-30 days",
    "Above 30 days"
]


def assign_category(row):

    if not row["seen_before"]:
        return "Unseen skill"

    hours = row["time_gap_minutes"] / 60.0

    if hours <= 1:
        return "0-1 hour"

    elif hours <= 24:
        return "1-24 hours"

    elif hours <= 168:
        return "1-7 days"

    elif hours <= 720:
        return "7-30 days"

    else:
        return "Above 30 days"


def calculate_metrics(group):

    y_true = group["actual_correct"].to_numpy()

    y_prob = group["predicted_probability"].to_numpy()

    y_pred = (y_prob >= 0.5).astype(int)

    if len(np.unique(y_true)) == 2:

        auc = roc_auc_score(y_true, y_prob)

        balanced_acc = balanced_accuracy_score(
            y_true, y_pred
        )

    else:

        auc = np.nan
        balanced_acc = np.nan

    return {
        "Samples": len(group),

        "Correct Response Rate": y_true.mean(),

        "AUC": auc,

        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_prob)
        ),

        "Log Loss": log_loss(
            y_true, y_prob, labels=[0, 1]
        ),

        "Balanced Accuracy": balanced_acc
    }


def main():

    results = []

    reference = None

    identity_columns = [
        "student_id",
        "skill_id",
        "time_gap_minutes",
        "seen_before",
        "actual_correct"
    ]

    for mode in MODES:

        print("\n" + "=" * 60)

        print("MODEL:", mode)

        print("=" * 60)

        path = RESULTS_DIR / f"predictions_{mode}.csv"

        df = pd.read_csv(path)

        assert len(df) == 65973

        # Verify that all models evaluated
        # the same test examples in the same order

        if reference is None:

            reference = df[identity_columns].copy()

        else:

            pd.testing.assert_frame_equal(
                reference,
                df[identity_columns]
            )

        df["Gap Category"] = df.apply(
            assign_category,
            axis=1
        )

        for category in CATEGORIES:

            group = df[
                df["Gap Category"] == category
            ]

            if len(group) == 0:
                continue

            metrics = calculate_metrics(group)

            results.append({
                "Model": mode,
                "Gap Category": category,
                **metrics
            })

            print("\nCategory:", category)

            for name, value in metrics.items():

                print(f"{name}: {value:.6f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "gap_performance.csv",
        index=False
    )

    auc_table = results_df.pivot(
        index="Gap Category",
        columns="Model",
        values="AUC"
    ).reindex(
        index=CATEGORIES,
        columns=MODES
    )

    print("\nAUC COMPARISON BY TIME GAP")

    print(auc_table.to_string())

    auc_table.to_csv(
        RESULTS_DIR / "gap_auc_comparison.csv"
    )

    improvement = auc_table.subtract(
        auc_table["none"],
        axis=0
    )

    print("\nAUC CHANGE COMPARED WITH BASELINE")

    print(improvement.to_string())

    improvement.to_csv(
        RESULTS_DIR / "gap_auc_improvement.csv"
    )

    print("\nTime-gap performance analysis completed!")


if __name__ == "__main__":

    main()
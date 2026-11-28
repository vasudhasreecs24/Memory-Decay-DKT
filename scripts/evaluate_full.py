import numpy as np
import pandas as pd
import torch

from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    mean_squared_error,
    mean_absolute_error,
    log_loss,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix
)

from models.window_dkt import WindowDKT

from scripts.sequence_dataset import create_dataloaders

from scripts.train_forgetting import (
    predict_batch,
    DEVICE
)


MODEL_DIR = Path("results/full_training")

RESULTS_DIR = Path("results/final_evaluation")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODES = ["none", "global", "student", "skill"]


def load_model(mode):

    path = MODEL_DIR / f"dkt_{mode}_best.pth"

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )

    model = WindowDKT(
        num_skills=checkpoint["num_skills"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        mode=checkpoint["mode"],
        half_life_hours=checkpoint["half_life_hours"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


def evaluate_model(model, loader):

    all_targets = []
    all_probs = []

    all_students = []
    all_skills = []
    all_gaps = []
    all_seen = []

    with torch.no_grad():

        for batch_index, batch in enumerate(loader):

            logits = predict_batch(model, batch)

            probabilities = torch.sigmoid(logits)

            all_probs.extend(
                probabilities.cpu().numpy()
            )

            all_targets.extend(
                batch["target_correct"].numpy()
            )

            all_students.extend(
                batch["student_id"].numpy()
            )

            all_skills.extend(
                batch["target_skill"].numpy()
            )

            all_gaps.extend(
                batch["time_gap"].numpy()
            )

            all_seen.extend(
                batch["seen_before"].numpy()
            )

            if (batch_index + 1) % 500 == 0:

                print(
                    f"Evaluated batch "
                    f"{batch_index + 1}/{len(loader)}",
                    flush=True
                )

    y_true = np.asarray(
        all_targets,
        dtype=int
    )

    y_prob = np.asarray(all_probs)

    y_pred = (y_prob >= 0.5).astype(int)

    accuracy = accuracy_score(
        y_true, y_pred
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "AUC": roc_auc_score(y_true, y_prob),

        "Accuracy": accuracy,

        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_prob)
        ),

        "Log Loss": log_loss(
            y_true, y_prob, labels=[0, 1]
        ),

        "MAE": mean_absolute_error(
            y_true, y_prob
        ),

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "Error Rate": 1 - accuracy,

        "True Negatives": tn,

        "False Positives": fp,

        "False Negatives": fn,

        "True Positives": tp,

        "Test Samples": len(y_true)
    }

    predictions = pd.DataFrame({
        "student_id": all_students,
        "skill_id": all_skills,
        "time_gap_minutes": all_gaps,
        "seen_before": all_seen,
        "actual_correct": y_true,
        "predicted_probability": y_prob,
        "predicted_correct": y_pred
    })

    return metrics, predictions


def main():

    print("Device:", DEVICE)

    print("Loading held-out test dataset...")

    loaders = create_dataloaders()

    test_loader = loaders["test"]

    results = []

    for mode in MODES:

        print("\n" + "=" * 60)

        print("TEST EVALUATION:", mode)

        print("=" * 60)

        model, checkpoint = load_model(mode)

        print(
            "Best training epoch:",
            checkpoint["epoch"]
        )

        metrics, predictions = evaluate_model(
            model,
            test_loader
        )

        assert metrics["Test Samples"] == 65973

        record = {
            "Model": mode,

            "Best Epoch": checkpoint["epoch"],

            "Half Life": (
                checkpoint["half_life_hours"]
                if mode != "none"
                else "N/A"
            ),

            **metrics
        }

        results.append(record)

        for name, value in metrics.items():

            print(f"{name}: {value:.6f}")

        predictions.to_csv(
            RESULTS_DIR / f"predictions_{mode}.csv",
            index=False
        )

        pd.DataFrame(results).to_csv(
            RESULTS_DIR / "final_test_results.csv",
            index=False
        )

    df = pd.DataFrame(results)

    print("\nFINAL TEST COMPARISON")

    columns = [
        "Model",
        "AUC",
        "Accuracy",
        "RMSE",
        "Log Loss",
        "MAE",
        "F1 Score",
        "Balanced Accuracy",
        "Error Rate"
    ]

    print(
        df[columns].to_string(index=False)
    )

    print("\nAll four models evaluated successfully!")

    print("Results saved to:", RESULTS_DIR)


if __name__ == "__main__":

    main()
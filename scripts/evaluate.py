
import torch
import numpy as np
from pathlib import Path
import sys

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    mean_squared_error
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.dkt import DKT
from train import prepare_sequences
from data_loader import load_splits


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def evaluate_model():

    checkpoint = torch.load(
        "results/dkt_model.pth",
        map_location=DEVICE,
        weights_only=False
    )

    num_skills = checkpoint["num_skills"]

    model = DKT(
        num_skills=num_skills,
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Load the separate test split
    _, _, test_data, loaded_num_skills = load_splits()

    if loaded_num_skills != num_skills:
        raise ValueError(
            "Skill count does not match the trained model."
        )

    test_sequences = prepare_sequences(
        test_data, num_skills
    )

    all_targets = []
    all_predictions = []

    with torch.no_grad():

        for sequence in test_sequences:

            x = torch.tensor(
                sequence["interactions"],
                dtype=torch.long
            ).unsqueeze(0).to(DEVICE)

            target_skills = torch.tensor(
                sequence["next_skills"],
                dtype=torch.long
            ).to(DEVICE)

            logits = model(
                x,
                skill_ids=target_skills,
                time_gaps=sequence["time_gaps"],
                student_ids=sequence["student_id"]
            ).squeeze(0)

            selected_logits = logits.gather(
                1,
                target_skills.unsqueeze(1)
            ).squeeze(1)

            probabilities = torch.sigmoid(
                selected_logits
            ).cpu().numpy()

            all_predictions.extend(probabilities)
            all_targets.extend(sequence["next_answers"])

    all_targets = np.array(all_targets)
    all_predictions = np.array(all_predictions)

    if len(np.unique(all_targets)) < 2:
        raise ValueError(
            "Test data must contain both correct and incorrect answers for AUC."
        )

    predicted_classes = (
        all_predictions >= 0.5
    ).astype(int)

    auc = roc_auc_score(
        all_targets, all_predictions
    )

    accuracy = accuracy_score(
        all_targets, predicted_classes
    )

    rmse = np.sqrt(
        mean_squared_error(
            all_targets, all_predictions
        )
    )

    print("\n===== DKT Test Results =====")
    print(f"AUC      : {auc:.4f}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"RMSE     : {rmse:.4f}")


if __name__ == "__main__":
    evaluate_model()

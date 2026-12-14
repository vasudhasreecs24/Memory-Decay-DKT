
import sys
from pathlib import Path

import torch
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    mean_squared_error
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data_loader import load_splits
from models.dkt import DKT


# Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False

MODEL_PATH = PROJECT_ROOT / "results" / "dkt_model.pth"


def evaluate_model():

    print("Loading saved DKT model...")

    # Load best saved checkpoint
    checkpoint = torch.load(
        MODEL_PATH,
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

    print("Model loaded successfully.")

    # Load test dataset
    _, _, test_sequences, loaded_num_skills = load_splits()

    if loaded_num_skills != num_skills:
        raise ValueError("Skill count does not match the model.")

    all_targets = []
    all_predictions = []

    print("\nEvaluating on test data...")

    # Evaluate one student sequence at a time
    with torch.no_grad():

        for sequence in test_sequences:

            skills = sequence["skills"]
            answers = sequence["correct"]

            # Skip sequences with fewer than 2 interactions
            if len(skills) < 2:
                continue

            # Create interaction IDs:
            # interaction = skill_id + answer * num_skills
            interactions = [
                skill + answer * num_skills
                for skill, answer in zip(skills, answers)
            ]

            # Input: all interactions except the last
            inputs = torch.tensor(
                interactions[:-1],
                dtype=torch.long
            ).unsqueeze(0).to(DEVICE)

            # Target: next interaction's skill and correctness
            target_skills = torch.tensor(
                skills[1:],
                dtype=torch.long
            ).unsqueeze(0).to(DEVICE)

            target_answers = np.asarray(
                answers[1:],
                dtype=np.float32
            )

            # Forward pass
            logits = model(inputs)

            # Select prediction for the actual next skill
            selected_logits = logits.gather(
                2,
                target_skills.unsqueeze(-1)
            ).squeeze(-1)

            probabilities = torch.sigmoid(
                selected_logits
            ).squeeze(0).cpu().numpy()

            all_predictions.extend(probabilities.tolist())
            all_targets.extend(target_answers.tolist())

    all_targets = np.asarray(all_targets)
    all_predictions = np.asarray(all_predictions)

    if len(all_targets) == 0:
        raise ValueError("No valid test interactions found.")

    if len(np.unique(all_targets)) < 2:
        raise ValueError(
            "Test data must contain both correct and incorrect answers for AUC."
        )

    # Convert probabilities into predicted classes
    predicted_classes = (
        all_predictions >= 0.5
    ).astype(int)
    print("\nClass Distribution:")

    unique, counts = np.unique(
       all_targets,
       return_counts=True
    )

    for label, count in zip(unique, counts):
        print(
                f"Class {label}: {count} "
                f"({count / len(all_targets) * 100:.2f}%)"
            )
    
          

    majority_accuracy = max(counts) / sum(counts)

    print(
    f"Majority Class Baseline Accuracy: "
    f"{majority_accuracy:.4f}"
    )

    # Calculate evaluation metrics
    auc = roc_auc_score(
        all_targets,
        all_predictions
    )

    accuracy = accuracy_score(
        all_targets,
        predicted_classes
    )

    rmse = np.sqrt(
        mean_squared_error(
            all_targets,
            all_predictions
        )
    )

    # Display results
    print("\n========== DKT BASELINE TEST RESULTS ==========")
    print(f"Number of test predictions: {len(all_targets)}")
    print(f"AUC      : {auc:.4f}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"RMSE     : {rmse:.4f}")
    print("===============================================")


if __name__ == "__main__":
    evaluate_model()

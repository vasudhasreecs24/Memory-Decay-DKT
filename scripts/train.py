
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data_loader import load_splits
from models.dkt import DKT


# Configuration
NUM_EPOCHS = 50
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001
PATIENCE = 5
EMBEDDING_DIM = 64
HIDDEN_DIM = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def prepare_sequences(data, num_skills):

    sequences = []

    for student_id, group in data.groupby("student_id"):

        group = group.sort_values("timestamp")

        skills = group["skill_id"].tolist()
        answers = group["correctness"].tolist()
        time_gaps = group["time_gap"].tolist()

        interactions = [
            skill + answer * num_skills
            for skill, answer in zip(skills, answers)
        ]

        if len(interactions) < 2:
            continue

        sequences.append({
            "interactions": interactions[:-1],
            "next_skills": skills[1:],
            "next_answers": answers[1:],
            "time_gaps": time_gaps[1:],
            "student_id": student_id
        })

    return sequences


def run_epoch(model, sequences, criterion, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_sequences = 0

    for sequence in sequences:

        x = torch.tensor(
            sequence["interactions"],
            dtype=torch.long
        ).unsqueeze(0).to(DEVICE)

        target_skills = torch.tensor(
            sequence["next_skills"],
            dtype=torch.long
        ).to(DEVICE)

        targets = torch.tensor(
            sequence["next_answers"],
            dtype=torch.float32
        ).to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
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

            loss = criterion(
                selected_logits,
                targets
            )

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        total_sequences += 1

    return total_loss / max(total_sequences, 1)


def train_model():

    os.makedirs("results", exist_ok=True)

    # Load separate datasets
    (
        train_data,
        validation_data,
        test_data,
        num_skills
    ) = load_splits()

    train_sequences = prepare_sequences(
        train_data, num_skills
    )

    validation_sequences = prepare_sequences(
        validation_data, num_skills
    )

    model = DKT(
        num_skills=num_skills,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM
    ).to(DEVICE)

    optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

    criterion = nn.BCEWithLogitsLoss()

    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    print("\nTraining started...")
    print("Device:", DEVICE)

    for epoch in range(NUM_EPOCHS):

        train_loss = run_epoch(
            model,
            train_sequences,
            criterion,
            optimizer
        )

        validation_loss = run_epoch(
            model,
            validation_sequences,
            criterion
        )

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Training Loss: {train_loss:.4f} "
            f"Validation Loss: {validation_loss:.4f}"
        )

        # Save the best model based on validation loss
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            epochs_without_improvement = 0
            torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "num_skills": num_skills,
                        "embedding_dim": EMBEDDING_DIM,
                        "hidden_dim": HIDDEN_DIM,
                        "best_validation_loss": best_validation_loss
                    },
                    "results/dkt_model.pth")
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break
            
            

    print("\nTraining completed!")
    print("Best validation loss:", best_validation_loss)
    print("Best model saved in results/dkt_model.pth")


if __name__ == "__main__":
    train_model()

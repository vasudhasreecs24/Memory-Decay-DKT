import gc
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from data_loader import load_splits
from models.dkt import DKT


# Configuration
NUM_EPOCHS = 20
BATCH_SIZE = 1
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.0001
PATIENCE = 5
EMBEDDING_DIM = 64
HIDDEN_DIM = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False

class DKTSequenceDataset(Dataset):
    def __init__(self, sequences, num_skills):
        self.samples = []

        for sequence in sequences:
            skills = sequence["skills"]
            answers = sequence["correct"]
            gaps = sequence["time_gaps"]

            interactions = [
                skill + answer * num_skills
                for skill, answer in zip(skills, answers)
            ]

            if len(interactions) < 2:
                continue

            self.samples.append({
                "inputs": torch.tensor(
                    interactions[:-1], dtype=torch.long
                ),
                "target_skills": torch.tensor(
                    skills[1:], dtype=torch.long
                ),
                "target_answers": torch.tensor(
                    answers[1:], dtype=torch.float32
                ),
                "time_gaps": torch.tensor(
                    gaps[1:], dtype=torch.float32
                )
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_sequences(batch):
    inputs = pad_sequence(
        [item["inputs"] for item in batch],
        batch_first=True,
        padding_value=0
    )

    target_skills = pad_sequence(
        [item["target_skills"] for item in batch],
        batch_first=True,
        padding_value=0
    )

    target_answers = pad_sequence(
        [item["target_answers"] for item in batch],
        batch_first=True,
        padding_value=0
    )

    time_gaps = pad_sequence(
        [item["time_gaps"] for item in batch],
        batch_first=True,
        padding_value=0
    )

    lengths = torch.tensor(
        [len(item["inputs"]) for item in batch],
        dtype=torch.long
    )

    return inputs, target_skills, target_answers, time_gaps, lengths


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_valid = 0

    for inputs, target_skills, target_answers, time_gaps, lengths in loader:

        inputs = inputs.to(DEVICE)
        target_skills = target_skills.to(DEVICE)
        target_answers = target_answers.to(DEVICE)
        lengths = lengths.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            logits = model(inputs)

            selected_logits = logits.gather(
                2,
                target_skills.unsqueeze(-1)
            ).squeeze(-1)

            positions = torch.arange(
                inputs.size(1), device=DEVICE
            ).unsqueeze(0)

            mask = positions < lengths.unsqueeze(1)

            loss_values = criterion(
                selected_logits,
                target_answers
            )

            loss = loss_values[mask].mean()

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=5.0
                )

                optimizer.step()

        valid_count = mask.sum().item()

        total_loss += loss.item() * valid_count
        total_valid += valid_count

    return total_loss / max(total_valid, 1)


def train_model():

    os.makedirs("results", exist_ok=True)

    train_sequences, validation_sequences, test_sequences, num_skills = (
        load_splits()
    )

    train_dataset = DKTSequenceDataset(
        train_sequences, num_skills
    )

    validation_dataset = DKTSequenceDataset(
        validation_sequences, num_skills
    )
    # Release original data after converting it into PyTorch datasets
    del train_sequences
    del validation_sequences
    del test_sequences

    gc.collect()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_sequences
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_sequences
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

    criterion = nn.BCEWithLogitsLoss(reduction="none")

    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    print("\nTraining started...")
    print("Device:", DEVICE)
    print("Number of skills:", num_skills)
    print("Training sequences:", len(train_dataset))
    print("Validation sequences:", len(validation_dataset))
    print("Batch size:", BATCH_SIZE)

    for epoch in range(NUM_EPOCHS):

        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        validation_loss = run_epoch(
            model,
            validation_loader,
            criterion
        )

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Training Loss: {train_loss:.4f} "
            f"Validation Loss: {validation_loss:.4f}"
        )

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
                "results/dkt_model.pth"
            )

            print("Best model saved.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break

    print("\nTraining completed!")
    print("Best validation loss:", best_validation_loss)
    print("Model saved at results/dkt_model.pth")


if __name__ == "__main__":
    train_model()

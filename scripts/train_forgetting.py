import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    mean_squared_error,
    log_loss
)

from models.window_dkt import WindowDKT
from scripts.sequence_dataset import create_dataloaders


# Configuration
SEED = 42
NUM_SKILLS = 196
EPOCHS = 2
LEARNING_RATE = 0.001

# Initial smoke test
MAX_TRAIN_BATCHES = 100
MAX_VAL_BATCHES = 50

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

RESULTS_DIR = Path("results/forgetting_smoke")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODES = ["none", "global", "student", "skill"]


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def predict_batch(model, batch):

    return model(
        interaction_ids=batch["interaction_ids"].to(DEVICE),
        lengths=batch["length"].to(DEVICE),
        target_skills=batch["target_skill"].to(DEVICE),
        time_gaps=batch["time_gap"].to(DEVICE),
        seen_before=batch["seen_before"].to(DEVICE)
    )


def train_epoch(model, loader, optimizer, criterion):

    model.train()

    total_loss = 0
    total_samples = 0

    for batch_index, batch in enumerate(loader):

        if (
            MAX_TRAIN_BATCHES is not None
            and batch_index >= MAX_TRAIN_BATCHES
        ):
            break

        targets = batch["target_correct"].to(DEVICE)

        optimizer.zero_grad()

        logits = predict_batch(model, batch)

        loss = criterion(logits, targets)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=5.0
        )

        optimizer.step()

        total_loss += loss.item() * targets.numel()
        total_samples += targets.numel()

        if (batch_index + 1) % 25 == 0:

            print(
                f"Batch {batch_index + 1} "
                f"| Loss: {loss.item():.4f}",
                flush=True
            )

    return total_loss / total_samples


def evaluate(model, loader):

    model.eval()

    all_targets = []
    all_probs = []

    with torch.no_grad():

        for batch_index, batch in enumerate(loader):

            if (
                MAX_VAL_BATCHES is not None
                and batch_index >= MAX_VAL_BATCHES
            ):
                break

            logits = predict_batch(model, batch)

            probabilities = torch.sigmoid(logits)

            all_probs.extend(
                probabilities.cpu().numpy()
            )

            all_targets.extend(
                batch["target_correct"].numpy()
            )

    y_true = np.asarray(all_targets)
    y_prob = np.asarray(all_probs)

    y_pred = (y_prob >= 0.5).astype(int)

    auc = (
        roc_auc_score(y_true, y_prob)
        if len(np.unique(y_true)) == 2
        else float("nan")
    )

    accuracy = accuracy_score(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_prob)
    )

    ll = log_loss(
        y_true, y_prob, labels=[0, 1]
    )

    return {
        "AUC": auc,
        "Accuracy": accuracy,
        "RMSE": rmse,
        "Log Loss": ll
    }


def main():

    set_seed()

    print("Device:", DEVICE)
    print("Loading actual ASSISTments dataset...")

    loaders = create_dataloaders()

    criterion = nn.BCEWithLogitsLoss()

    # Common initial backbone for fair comparison
    set_seed()

    reference = WindowDKT(
        num_skills=NUM_SKILLS,
        mode="none"
    )

    backbone = {
        name: value.clone()
        for name, value in reference.state_dict().items()
        if name.startswith(
            ("embedding.", "lstm.", "fc.")
        )
    }

    for mode in MODES:

        print("\n" + "=" * 50)
        print("Training model:", mode)
        print("=" * 50)

        set_seed()

        model = WindowDKT(
            num_skills=NUM_SKILLS,
            mode=mode
        ).to(DEVICE)

        model.load_state_dict(
            backbone, strict=False
        )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        if mode != "none":

            initial_decay = [
                p.detach().clone()
                for p in model.decay.parameters()
            ]

        for epoch in range(EPOCHS):

            set_seed()

            print(f"\nEpoch {epoch + 1}/{EPOCHS}")

            train_loss = train_epoch(
                model,
                loaders["train"],
                optimizer,
                criterion
            )

            metrics = evaluate(
                model,
                loaders["validation"]
            )

            print(f"Training Loss: {train_loss:.4f}")

            for name, value in metrics.items():

                print(f"{name}: {value:.4f}")

        if mode != "none":

            updated = any(
                not torch.equal(before, after.detach())
                for before, after in zip(
                    initial_decay,
                    model.decay.parameters()
                )
            )

            print(
                "Forgetting parameters updated:",
                updated
            )

        save_path = RESULTS_DIR / f"dkt_{mode}.pth"

        torch.save(
            model.state_dict(),
            save_path
        )

        print("Model saved:", save_path)

    print("\nAll four smoke-test models completed!")


if __name__ == "__main__":

    main()
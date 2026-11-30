import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    mean_squared_error,
    log_loss
)

from models.window_dkt import WindowDKT

from scripts.sequence_dataset import create_dataloaders

from scripts.train_forgetting import (
    set_seed,
    predict_batch,
    DEVICE
)


# Configuration
NUM_SKILLS = 196
HALF_LIFE = 720
EPOCHS = 10
PATIENCE = 3
LEARNING_RATE = 0.001
BATCH_SIZE = 32
SEED = 42

MODES = ["none", "global", "student", "skill"]

RESULTS_DIR = Path("results/full_training")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def train_epoch(model, loader, optimizer, criterion):

    model.train()

    total_loss = 0
    total_samples = 0

    for batch_index, batch in enumerate(loader):

        targets = batch["target_correct"].to(DEVICE)

        optimizer.zero_grad()

        logits = predict_batch(model, batch)

        loss = criterion(logits, targets)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        total_loss += loss.item() * targets.numel()
        total_samples += targets.numel()

        if (batch_index + 1) % 1000 == 0:

            print(
                f"Batch {batch_index + 1}/{len(loader)}"
                f" | Average Loss: "
                f"{total_loss / total_samples:.4f}",
                flush=True
            )

    return total_loss / total_samples


def evaluate_full(model, loader):

    model.eval()

    all_targets = []
    all_probs = []

    with torch.no_grad():

        for batch in loader:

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

    return {
        "AUC": roc_auc_score(y_true, y_prob),

        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_prob)
        ),

        "Log Loss": log_loss(
            y_true, y_prob, labels=[0, 1]
        )
    }


def main():

    set_seed()

    print("Device:", DEVICE)

    loaders = create_dataloaders()

    train_dataset = loaders["train"].dataset

    val_loader = loaders["validation"]

    criterion = nn.BCEWithLogitsLoss()

    # Identical starting backbone
    reference = WindowDKT(
        num_skills=NUM_SKILLS,
        mode="none"
    )

    backbone = {
        name: value.clone()
        for name, value
        in reference.state_dict().items()
        if name.startswith(
            ("embedding.", "lstm.", "fc.")
        )
    }

    history = []
    best_results = []

    for mode in MODES:

        set_seed()

        print("\n" + "=" * 60)
        print("FULL TRAINING:", mode)
        print("=" * 60)

        model = WindowDKT(
            num_skills=NUM_SKILLS,
            mode=mode,
            half_life_hours=HALF_LIFE
        ).to(DEVICE)

        model.load_state_dict(
            backbone,
            strict=False
        )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        best_loss = float("inf")
        best_record = None
        patience_counter = 0

        save_path = (
            RESULTS_DIR / f"dkt_{mode}_best.pth"
        )

        for epoch in range(EPOCHS):

            start_time = time.perf_counter()

            print(f"\nEpoch {epoch + 1}/{EPOCHS}")

            generator = torch.Generator()
            generator.manual_seed(SEED + epoch)

            train_loader = DataLoader(
                train_dataset,
                batch_size=BATCH_SIZE,
                shuffle=True,
                generator=generator,
                num_workers=0
            )

            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                criterion
            )

            metrics = evaluate_full(
                model,
                val_loader
            )

            elapsed = time.perf_counter() - start_time

            record = {
                "Model": mode,
                "Half Life": (
                    HALF_LIFE
                    if mode != "none"
                    else "N/A"
                ),
                "Epoch": epoch + 1,
                "Training Loss": train_loss,
                **metrics,
                "Time Seconds": elapsed
            }

            history.append(record)

            pd.DataFrame(history).to_csv(
                RESULTS_DIR / "training_history.csv",
                index=False
            )

            print(f"Training Loss: {train_loss:.4f}")

            for name, value in metrics.items():

                print(f"{name}: {value:.4f}")

            print(
                f"Epoch time: {elapsed / 60:.2f} minutes"
            )

            # Select checkpoint using validation loss
            if metrics["Log Loss"] < best_loss:

                best_loss = metrics["Log Loss"]
                best_record = record.copy()

                patience_counter = 0

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "mode": mode,
                    "num_skills": NUM_SKILLS,
                    "embedding_dim": 64,
                    "hidden_dim": 128,
                    "half_life_hours": HALF_LIFE,
                    "epoch": epoch + 1,
                    "validation_metrics": metrics
                }, save_path)

                print("Best checkpoint saved!")

            else:

                patience_counter += 1

                print(
                    f"Early stopping counter: "
                    f"{patience_counter}/{PATIENCE}"
                )

            if patience_counter >= PATIENCE:

                print("Early stopping triggered.")
                break

        best_results.append(best_record)

        pd.DataFrame(best_results).to_csv(
            RESULTS_DIR / "best_validation_results.csv",
            index=False
        )

    print("\nFINAL VALIDATION COMPARISON")

    print(
        pd.DataFrame(best_results).to_string(
            index=False
        )
    )

    print("\nFull training completed!")


if __name__ == "__main__":

    main()
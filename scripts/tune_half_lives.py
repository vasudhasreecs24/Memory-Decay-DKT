import math
import time
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from torch.utils.data import DataLoader, Subset

from models.window_dkt import WindowDKT

from scripts.sequence_dataset import create_dataloaders

from scripts.train_forgetting import (
    set_seed,
    train_epoch,
    evaluate,
    DEVICE
)


HALF_LIVES = [24, 72, 168, 720]

MODES = ["global", "student", "skill"]

EPOCHS = 2
SEED = 42
LEARNING_RATE = 0.001

RESULTS_DIR = Path("results/half_life_tuning")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def verify_initial_rate(model, mode, half_life):

    expected = math.log(2) / half_life

    if mode == "global":

        rates = F.softplus(
            model.decay.raw_lambda
        )

    elif mode == "student":

        rates = F.softplus(
            model.decay.rate_layer.bias
        )

    else:

        rates = F.softplus(
            model.decay.raw_lambda.weight
        )

    assert torch.allclose(
        rates,
        torch.full_like(rates, expected),
        rtol=1e-5
    ), "Incorrect initial forgetting rate."


def main():

    set_seed()

    print("Device:", DEVICE)

    loaders = create_dataloaders()

    train_dataset = loaders["train"].dataset

    val_dataset = loaders["validation"].dataset

    # Fixed random validation subset
    generator = torch.Generator().manual_seed(SEED)

    val_indices = torch.randperm(
        len(val_dataset),
        generator=generator
    )[:1600].tolist()

    val_loader = DataLoader(
        Subset(val_dataset, val_indices),
        batch_size=32,
        shuffle=False
    )

    criterion = nn.BCEWithLogitsLoss()

    reference = WindowDKT(
        num_skills=196,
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

    configurations = [("none", 24)]

    configurations += [
        (mode, half_life)
        for half_life in HALF_LIVES
        for mode in MODES
    ]

    results = []

    for mode, half_life in configurations:

        start_time = time.perf_counter()

        print("\n" + "=" * 60)

        print("Model:", mode)

        print("Initial half-life:", half_life)

        print("=" * 60)

        set_seed()

        model = WindowDKT(
            num_skills=196,
            mode=mode,
            half_life_hours=half_life
        ).to(DEVICE)

        model.load_state_dict(
            backbone,
            strict=False
        )

        if mode != "none":

            verify_initial_rate(
                model, mode, half_life
            )

            print("Initial rate verified: True")

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        for epoch in range(EPOCHS):

            print(
                f"\nEpoch {epoch + 1}/{EPOCHS}"
            )

            # Same samples and order across models,
            # but different samples across epochs
            generator = torch.Generator()

            generator.manual_seed(SEED + epoch)

            train_indices = torch.randperm(
                len(train_dataset),
                generator=generator
            )[:3200].tolist()

            train_loader = DataLoader(
                Subset(
                    train_dataset,
                    train_indices
                ),
                batch_size=32,
                shuffle=False
            )

            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                criterion
            )

            metrics = evaluate(
                model,
                val_loader
            )

            print(
                f"Training Loss: {train_loss:.4f}"
            )

            for name, value in metrics.items():

                print(f"{name}: {value:.4f}")

            results.append({
                "Model": mode,
                "Half Life": (
                    half_life
                    if mode != "none"
                    else "N/A"
                ),
                "Epoch": epoch + 1,
                "Training Loss": train_loss,
                **metrics
            })

            pd.DataFrame(results).to_csv(
                RESULTS_DIR / "tuning_results.csv",
                index=False
            )

        save_path = (
            RESULTS_DIR
            / f"dkt_{mode}_{half_life}h.pth"
        )

        torch.save(
            model.state_dict(),
            save_path
        )

        elapsed = (
            time.perf_counter() - start_time
        )

        print("Model saved:", save_path)

        print(
            f"Training time: {elapsed:.2f} seconds"
        )

    df = pd.DataFrame(results)

    final_results = df[
        df["Epoch"] == EPOCHS
    ].sort_values(
        "AUC",
        ascending=False
    )

    print("\nFINAL TUNING COMPARISON")

    print(
        final_results.to_string(index=False)
    )

    final_results.to_csv(
        RESULTS_DIR / "final_comparison.csv",
        index=False
    )

    print("\nHalf-life tuning completed!")


if __name__ == "__main__":

    main()
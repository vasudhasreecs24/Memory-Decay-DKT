import torch
import torch.nn as nn

from models.window_dkt import WindowDKT
from scripts.sequence_dataset import create_dataloaders


torch.manual_seed(42)

loaders = create_dataloaders()

batch = next(iter(loaders["train"]))

loss_function = nn.BCEWithLogitsLoss()

modes = [
    "none",
    "global",
    "student",
    "skill"
]

for mode in modes:

    torch.manual_seed(42)

    model = WindowDKT(
        num_skills=196,
        mode=mode
    )

    logits = model(
        interaction_ids=batch["interaction_ids"],
        lengths=batch["length"],
        target_skills=batch["target_skill"],
        time_gaps=batch["time_gap"],
        seen_before=batch["seen_before"]
    )

    loss = loss_function(
        logits,
        batch["target_correct"]
    )

    loss.backward()

    probabilities = torch.sigmoid(logits)

    print("\nModel:", mode)
    print("Output shape:", logits.shape)
    print("Loss:", loss.item())

    print(
        "Finite predictions:",
        torch.isfinite(probabilities).all().item()
    )

    print(
        "Gradient test:",
        model.fc.weight.grad is not None
    )

    if mode != "none":

        gradients = [
            p.grad for p in model.decay.parameters()
        ]

        print(
            "Forgetting gradient test:",
            all(
                g is not None
                and torch.isfinite(g).all().item()
                for g in gradients
            )
        )

print("\nAll model tests completed!")
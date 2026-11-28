import math
import torch
import torch.nn.functional as F

from pathlib import Path
from models.window_dkt import WindowDKT


RESULTS_DIR = Path("results/forgetting_smoke")

INITIAL_RATE = math.log(2) / 24


def load_model(mode):

    model = WindowDKT(
        num_skills=196,
        mode=mode
    )

    path = RESULTS_DIR / f"dkt_{mode}.pth"

    model.load_state_dict(
        torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model


with torch.no_grad():

    print("Initial forgetting rate:", INITIAL_RATE)
    print("Initial half-life: 24 hours")

    # Global forgetting
    global_model = load_model("global")

    global_rate = F.softplus(
        global_model.decay.raw_lambda
    ).item()

    print("\nGLOBAL FORGETTING")
    print("Learned rate:", global_rate)
    print(
        "Learned half-life:",
        math.log(2) / global_rate,
        "hours"
    )

    # Student-specific forgetting
    student_model = load_model("student")

    weights = student_model.decay.rate_layer.weight
    bias = student_model.decay.rate_layer.bias

    print("\nSTUDENT-SPECIFIC FORGETTING")

    print(
        "Rate layer weight norm:",
        weights.norm().item()
    )

    print(
        "Rate layer bias:",
        bias.item()
    )

    print(
        "History-dependent weights learned:",
        torch.any(weights != 0).item()
    )

    # Skill-specific forgetting
    skill_model = load_model("skill")

    skill_rates = F.softplus(
        skill_model.decay.raw_lambda.weight
    ).flatten()

    half_lives = math.log(2) / skill_rates

    print("\nSKILL-SPECIFIC FORGETTING")

    print("Number of skill rates:", len(skill_rates))
    print("Minimum rate:", skill_rates.min().item())
    print("Maximum rate:", skill_rates.max().item())
    print("Average rate:", skill_rates.mean().item())

    print(
        "Rate standard deviation:",
        skill_rates.std().item()
    )

    print(
        "Minimum half-life:",
        half_lives.min().item(),
        "hours"
    )

    print(
        "Maximum half-life:",
        half_lives.max().item(),
        "hours"
    )

    print("\nFirst 10 skill forgetting rates:")

    for i in range(10):

        print(
            f"Skill {i}: "
            f"Rate = {skill_rates[i].item():.6f}, "
            f"Half-life = {half_lives[i].item():.2f} hours"
        )

print("\nForgetting parameter inspection completed!")
import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pathlib import Path

from models.window_dkt import WindowDKT

from scripts.sequence_dataset import create_dataloaders


MODEL_DIR = Path("results/full_training")

RESULTS_DIR = Path("results/final_evaluation")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

INITIAL_HALF_LIFE = 720

INITIAL_RATE = math.log(2) / INITIAL_HALF_LIFE


def load_model(mode):

    checkpoint = torch.load(
        MODEL_DIR / f"dkt_{mode}_best.pth",
        map_location="cpu",
        weights_only=False
    )

    model = WindowDKT(
        num_skills=checkpoint["num_skills"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        mode=checkpoint["mode"],
        half_life_hours=checkpoint["half_life_hours"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


def print_statistics(rates):

    half_lives = math.log(2) / rates

    print("Minimum rate:", rates.min())
    print("Maximum rate:", rates.max())
    print("Mean rate:", rates.mean())
    print("Median rate:", np.median(rates))
    print("Rate standard deviation:", rates.std())

    print(
        "Minimum half-life (hours):",
        half_lives.min()
    )

    print(
        "Maximum half-life (hours):",
        half_lives.max()
    )

    print(
        "Mean half-life (hours):",
        half_lives.mean()
    )

    print(
        "Median half-life (hours):",
        np.median(half_lives)
    )

    return half_lives


def main():

    print("INITIAL CONFIGURATION")
    print("=" * 60)

    print("Initial rate:", INITIAL_RATE)

    print(
        "Initial half-life:",
        INITIAL_HALF_LIFE,
        "hours"
    )

    with torch.no_grad():

        # Global forgetting

        global_model = load_model("global")

        global_rate = F.softplus(
            global_model.decay.raw_lambda
        ).item()

        global_half_life = (
            math.log(2) / global_rate
        )

        print("\nGLOBAL FORGETTING")
        print("=" * 60)

        print("Learned rate:", global_rate)

        print(
            "Learned half-life (hours):",
            global_half_life
        )

        print(
            "Learned half-life (days):",
            global_half_life / 24
        )

        pd.DataFrame([{
            "Initial Rate": INITIAL_RATE,
            "Learned Rate": global_rate,
            "Half Life Hours": global_half_life,
            "Half Life Days": global_half_life / 24
        }]).to_csv(
            RESULTS_DIR / "global_parameters.csv",
            index=False
        )


        # Skill-specific forgetting

        skill_model = load_model("skill")

        skill_rates = F.softplus(
            skill_model.decay.raw_lambda.weight
        ).flatten().numpy()

        print("\nSKILL-SPECIFIC FORGETTING")
        print("=" * 60)

        print(
            "Number of learned skill rates:",
            len(skill_rates)
        )

        skill_half_lives = print_statistics(
            skill_rates
        )

        skill_df = pd.DataFrame({
            "Skill ID": np.arange(len(skill_rates)),
            "Forgetting Rate": skill_rates,
            "Half Life Hours": skill_half_lives,
            "Half Life Days": skill_half_lives / 24
        })

        skill_df.to_csv(
            RESULTS_DIR / "skill_parameters.csv",
            index=False
        )

        print("\nFive fastest-decaying skills:")

        print(
            skill_df.nlargest(
                5, "Forgetting Rate"
            ).to_string(index=False)
        )

        print("\nFive slowest-decaying skills:")

        print(
            skill_df.nsmallest(
                5, "Forgetting Rate"
            ).to_string(index=False)
        )


        # Student-specific forgetting

        student_model = load_model("student")

        print("\nSTUDENT-SPECIFIC FORGETTING")
        print("=" * 60)

        print(
            "Rate layer weight norm:",
            student_model.decay.rate_layer.weight
            .norm().item()
        )

        loaders = create_dataloaders()

        validation_loader = loaders["validation"]

        records = []

        for batch in validation_loader:

            embedded = student_model.embedding(
                batch["interaction_ids"]
            )

            lstm_output, _ = student_model.lstm(
                embedded
            )

            indices = torch.arange(
                embedded.size(0)
            )

            hidden = lstm_output[
                indices,
                batch["length"] - 1
            ]

            rates = F.softplus(
                student_model.decay.rate_layer(
                    hidden
                )
            ).squeeze(-1)

            for i in range(len(rates)):

                # Only previously seen skills
                if not batch["seen_before"][i].item():
                    continue

                rate = rates[i].item()

                half_life = math.log(2) / rate

                records.append({
                    "Student ID":
                        batch["student_id"][i].item(),

                    "Skill ID":
                        batch["target_skill"][i].item(),

                    "Forgetting Rate": rate,

                    "Half Life Hours": half_life,

                    "Half Life Days": half_life / 24
                })

        student_df = pd.DataFrame(records)

        student_df.to_csv(
            RESULTS_DIR / "student_history_parameters.csv",
            index=False
        )

        print(
            "\nNumber of history-dependent rates:",
            len(student_df)
        )

        print(
            "Number of students:",
            student_df["Student ID"].nunique()
        )

        print_statistics(
            student_df["Forgetting Rate"].to_numpy()
        )

        student_summary = student_df.groupby(
            "Student ID"
        ).agg(
            Mean_Rate=("Forgetting Rate", "mean"),
            Std_Rate=("Forgetting Rate", "std"),
            Median_Half_Life=("Half Life Hours", "median"),
            Interactions=("Forgetting Rate", "count")
        ).reset_index()

        student_summary.to_csv(
            RESULTS_DIR / "student_parameter_summary.csv",
            index=False
        )

        print("\nSample student summaries:")

        print(
            student_summary.head(10).to_string(
                index=False
            )
        )

    print("\nFinal parameter inspection completed!")


if __name__ == "__main__":

    main()
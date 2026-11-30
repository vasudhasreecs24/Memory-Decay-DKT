"""
Multi-Seed Experiment Configuration

This file defines the seeds and experiment configurations.
The training pipeline must be made seed-configurable
before running the experiments.
"""

SEEDS = [42, 123, 2025, 7, 21]

MODELS = [
    "none",
    "global",
    "student",
    "skill"
]

RESULTS_FOLDER = "results/member4"

EPOCHS = 10

LEARNING_RATE = 0.001

BATCH_SIZE = 32


def display_experiment_plan():

    total = len(SEEDS) * len(MODELS)

    print("=" * 50)
    print("MEMBER 4 - MULTI SEED EXPERIMENT")
    print("=" * 50)

    print("Seeds:", SEEDS)

    print("Models:", MODELS)

    print("Total planned experiments:", total)

    print("\nExperiment combinations:")

    for seed in SEEDS:

        for model in MODELS:

            print(
                f"Seed: {seed} | Model: {model}"
            )


if __name__ == "__main__":

    display_experiment_plan()
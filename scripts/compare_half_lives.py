import numpy as np

from scripts.parquet_data_loader import load_sequences


splits = load_sequences()

seen_gaps = []

for sequence in splits["train"]:

    gaps = sequence["same_skill_gaps"][1:]
    seen = sequence["seen_before"][1:]

    seen_gaps.extend(gaps[seen])


hours = np.asarray(
    seen_gaps,
    dtype=np.float64
) / 60.0


half_lives = [24, 72, 168, 720]

print("\nHALF-LIFE COMPARISON")
print("=" * 60)

for half_life in half_lives:

    rate = np.log(2) / half_life

    decay = np.exp(-rate * hours)

    print(f"\nHalf-life: {half_life} hours")

    print(f"Initial rate: {rate:.8f}")
    print(f"Average decay: {decay.mean():.6f}")
    print(f"Median decay: {np.median(decay):.6f}")

    for threshold in [0.5, 0.1, 0.01, 0.001]:

        count = np.sum(decay < threshold)

        percentage = count / len(decay) * 100

        print(
            f"Decay below {threshold}: "
            f"{count} ({percentage:.2f}%)"
        )

print("\nHalf-life comparison completed!")
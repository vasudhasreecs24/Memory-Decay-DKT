import numpy as np

from scripts.parquet_data_loader import load_sequences


splits = load_sequences()

# Use only training data for design decisions
sequences = splits["train"]

all_gaps = []
seen_gaps = []
unseen_count = 0
total_targets = 0

for sequence in sequences:

    gaps = sequence["same_skill_gaps"][1:]
    seen = sequence["seen_before"][1:]

    all_gaps.extend(gaps)
    seen_gaps.extend(gaps[seen])

    unseen_count += np.sum(~seen)
    total_targets += len(gaps)


all_gaps = np.asarray(all_gaps)
seen_gaps = np.asarray(seen_gaps)

# Convert minutes to hours
hours = seen_gaps / 60.0

print("\nTIME GAP ANALYSIS")
print("=" * 50)

print("Total training targets:", total_targets)

print("Previously seen skills:", len(seen_gaps))
print("Previously unseen skills:", unseen_count)

print(
    "Unseen skill percentage:",
    round(unseen_count / total_targets * 100, 2)
)

print("\nSAME-SKILL TIME GAP STATISTICS")

print("Minimum hours:", hours.min())
print("Maximum hours:", hours.max())
print("Average hours:", hours.mean())
print("Median hours:", np.median(hours))

print("\nPERCENTILES")

for p in [25, 50, 75, 90, 95, 99]:

    print(
        f"{p}th percentile:",
        round(np.percentile(hours, p), 4),
        "hours"
    )

print("\nLONG TIME GAPS")

for threshold in [1, 12, 24, 48, 72, 168, 336]:

    count = np.sum(hours > threshold)
    percentage = count / len(hours) * 100

    print(
        f"Above {threshold} hours: "
        f"{count} ({percentage:.2f}%)"
    )


# Analyse the initial exponential decay
initial_rate = np.log(2) / 24

decay = np.exp(-initial_rate * hours)

print("\nEXPONENTIAL DECAY ANALYSIS")

print("Minimum decay:", decay.min())
print("Maximum decay:", decay.max())
print("Average decay:", decay.mean())
print("Median decay:", np.median(decay))

for threshold in [0.5, 0.1, 0.01, 0.001]:

    count = np.sum(decay < threshold)
    percentage = count / len(decay) * 100

    print(
        f"Decay below {threshold}: "
        f"{count} ({percentage:.2f}%)"
    )

print("\nTime gap analysis completed!")
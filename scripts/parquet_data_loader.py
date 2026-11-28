from pathlib import Path
import pandas as pd
import numpy as np


NUM_SKILLS = 196

DATA_PATH = (
    Path(__file__).resolve().parent
    / "student_sequences_with_splits.parquet"
)


def load_sequences():

    df = pd.read_parquet(DATA_PATH)

    if df["student_id"].duplicated().any():
        raise ValueError("Duplicate student IDs found.")

    splits = {
        "train": [],
        "validation": [],
        "test": []
    }

    skipped = 0

    for row in df.itertuples(index=False):

        skills = np.asarray(row.skill_ids, dtype=np.int64)
        correct = np.asarray(row.correct, dtype=np.int64)
        timestamps = pd.to_datetime(row.timestamps)

        n = len(skills)

        if not (n == len(correct) == len(timestamps)):
            raise ValueError("Sequence length mismatch.")

        if timestamps.isna().any():
            raise ValueError("Invalid timestamps.")

        if not timestamps.is_monotonic_increasing:
            raise ValueError("Timestamps are not sorted.")

        if np.any((skills < 0) | (skills >= NUM_SKILLS)):
            raise ValueError("Invalid skill ID.")

        if not np.isin(correct, [0, 1]).all():
            raise ValueError("Invalid correctness value.")

        if n < 2:
            skipped += 1
            continue

        previous_gaps = np.zeros(n, dtype=np.float32)
        same_skill_gaps = np.zeros(n, dtype=np.float32)
        seen_before = np.zeros(n, dtype=bool)

        last_seen = {}

        for i in range(n):

            current_time = timestamps[i]
            skill = int(skills[i])

            if i > 0:
                previous_gaps[i] = (
                    current_time - timestamps[i - 1]
                ).total_seconds() / 60.0

            if skill in last_seen:
                same_skill_gaps[i] = (
                    current_time - last_seen[skill]
                ).total_seconds() / 60.0

                seen_before[i] = True

            last_seen[skill] = current_time

        splits[row.split].append({
            "student_id": row.student_id,
            "skills": skills,
            "correct": correct,
            "previous_gaps": previous_gaps,
            "same_skill_gaps": same_skill_gaps,
            "seen_before": seen_before
        })

    print("Actual ASSISTments dataset loaded.")
    print("Number of skills:", NUM_SKILLS)
    print("Single-interaction students skipped:", skipped)

    for name, sequences in splits.items():

        interactions = sum(
            len(s["skills"]) for s in sequences
        )

        predictions = sum(
            len(s["skills"]) - 1 for s in sequences
        )

        print(f"\n{name.upper()}")
        print("Students:", len(sequences))
        print("Interactions:", interactions)
        print("Next-response examples:", predictions)

    return splits


if __name__ == "__main__":

    splits = load_sequences()

    print("\nParquet data loader test successful!")
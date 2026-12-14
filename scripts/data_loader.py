
import os
import re
import pandas as pd

NUM_SKILLS = 196

REQUIRED_COLUMNS = [
    "student_id",
    "skill_ids",
    "correct",
    "timestamps",
    "question_ids",
    "split"
]


def parse_sequence(value):
    return [int(x) for x in re.findall(r'-?\d+', str(value))]


def parse_timestamps(value):
    dates = re.findall(
        r'\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}',
        str(value)
    )
    return pd.to_datetime(
        dates,
        format="%Y-%m-%d %H:%M:%S"
    )


def load_one_file(path, split_name):
    df = pd.read_csv(path)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"{split_name} missing columns: {missing}")

    sequences = []

    for _, row in df.iterrows():
        skills = parse_sequence(row["skill_ids"])
        answers = parse_sequence(row["correct"])
        timestamps = parse_timestamps(row["timestamps"])
        questions = parse_sequence(row["question_ids"])

        if not (
            len(skills) == len(answers)
            == len(timestamps) == len(questions)
        ):
            raise ValueError(
                f"Sequence mismatch for student {row['student_id']}"
            )

        if not all(0 <= skill < NUM_SKILLS for skill in skills):
            raise ValueError("Skill ID outside range 0–195")

        if not all(answer in (0, 1) for answer in answers):
            raise ValueError("Correctness must be 0 or 1")

        # Sort all interaction features by timestamp together
        order = timestamps.argsort()

        skills = [skills[i] for i in order]
        answers = [answers[i] for i in order]
        questions = [questions[i] for i in order]
        timestamps = timestamps[order]

        # Previous-interaction gaps in minutes
        time_gaps = [0.0]

        for i in range(1, len(timestamps)):
            gap = (
                timestamps[i] - timestamps[i - 1]
            ).total_seconds() / 60

            time_gaps.append(gap)

        sequences.append({
            "student_id": row["student_id"],
            "skills": skills,
            "correct": answers,
            "timestamps": list(timestamps),
            "question_ids": questions,
            "time_gaps": time_gaps
        })

    return sequences


def load_splits(data_dir="data"):
    paths = {
        "train": os.path.join(data_dir, "train.csv"),
        "validation": os.path.join(data_dir, "validation.csv"),
        "test": os.path.join(data_dir, "test.csv")
    }

    for name, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {name} dataset: {path}"
            )

    print("Loading full 196-skill dataset...")

    train_data = load_one_file(paths["train"], "train")
    validation_data = load_one_file(paths["validation"], "validation")
    test_data = load_one_file(paths["test"], "test")

    print("\nDataset summary:")
    print("Training students:", len(train_data))
    print("Validation students:", len(validation_data))
    print("Test students:", len(test_data))
    print("Number of skills:", NUM_SKILLS)

    return train_data, validation_data, test_data, NUM_SKILLS


if __name__ == "__main__":
    train, validation, test, num_skills = load_splits()

    print("\nData loader test successful!")
    print("First student:", train[0]["student_id"])
    print("First five skills:", train[0]["skills"][:5])
    print("First five answers:", train[0]["correct"][:5])

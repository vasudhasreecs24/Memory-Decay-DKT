
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = [
    "student_id",
    "skill_id",
    "correctness",
    "timestamp",
    "time_gap"
]


def create_synthetic_data(
    num_students=100,
    num_skills=20,
    min_interactions=20,
    max_interactions=50
):
    records = []

    for student_id in range(num_students):
        count = np.random.randint(
            min_interactions,
            max_interactions + 1
        )

        timestamp = pd.Timestamp("2026-01-01")

        for _ in range(count):
            skill_id = np.random.randint(0, num_skills)
            correctness = np.random.randint(0, 2)
            time_gap = np.random.randint(1, 120)

            timestamp += pd.Timedelta(minutes=time_gap)

            records.append({
                "student_id": student_id,
                "skill_id": skill_id,
                "correctness": correctness,
                "timestamp": timestamp,
                "time_gap": time_gap
            })

    return pd.DataFrame(records)


def validate_data(data, split_name="dataset"):

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{split_name} is missing columns: {missing}"
        )

    data = data.copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], errors="coerce"
    )

    if data["timestamp"].isna().any():
        raise ValueError(
            f"{split_name} contains invalid timestamps."
        )

    data["skill_id"] = pd.to_numeric(
        data["skill_id"], errors="raise"
    ).astype(int)

    data["correctness"] = pd.to_numeric(
        data["correctness"], errors="raise"
    ).astype(int)

    if not data["correctness"].isin([0, 1]).all():
        raise ValueError(
            "Correctness must contain only 0 or 1."
        )

    if (data["skill_id"] < 0).any():
        raise ValueError("Skill IDs cannot be negative.")

    data = data.sort_values(
        ["student_id", "timestamp"]
    ).reset_index(drop=True)

    return data


def split_by_student(data):

    students = data["student_id"].unique()

    train_students, remaining_students = train_test_split(
        students,
        test_size=0.30,
        random_state=42
    )

    validation_students, test_students = train_test_split(
        remaining_students,
        test_size=0.50,
        random_state=42
    )

    train_data = data[
        data["student_id"].isin(train_students)
    ]

    validation_data = data[
        data["student_id"].isin(validation_students)
    ]

    test_data = data[
        data["student_id"].isin(test_students)
    ]

    return train_data, validation_data, test_data


def load_splits(data_dir="data"):

    train_path = os.path.join(data_dir, "train.csv")
    val_path = os.path.join(data_dir, "validation.csv")
    test_path = os.path.join(data_dir, "test.csv")

    # Use Member 1's files when all three are available
    if all(os.path.exists(path) for path in [
        train_path, val_path, test_path
    ]):

        print("Loading processed dataset files...")

        train_data = validate_data(
            pd.read_csv(train_path), "train.csv"
        )

        validation_data = validate_data(
            pd.read_csv(val_path), "validation.csv"
        )

        test_data = validate_data(
            pd.read_csv(test_path), "test.csv"
        )

    else:
        print("Processed files not found.")
        print("Creating synthetic data for pipeline testing...")

        data = create_synthetic_data()

        data = validate_data(data)

        train_data, validation_data, test_data = (
            split_by_student(data)
        )

        os.makedirs(data_dir, exist_ok=True)

        train_data.to_csv(
            train_path, index=False
        )

        validation_data.to_csv(
            val_path, index=False
        )

        test_data.to_csv(
            test_path, index=False
        )

    # Check that all splits use the same skill ID range
    all_skills = set(train_data["skill_id"].unique())

    for name, split in [
        ("validation", validation_data),
        ("test", test_data)
    ]:
        unknown_skills = (
            set(split["skill_id"].unique()) - all_skills
        )

        if unknown_skills:
            raise ValueError(
                f"{name} contains skill IDs not found in training: "
                f"{unknown_skills}"
            )

    num_skills = int(train_data["skill_id"].max()) + 1

    print("\nDataset split summary:")
    print("Training interactions:", len(train_data))
    print("Validation interactions:", len(validation_data))
    print("Test interactions:", len(test_data))
    print("Number of skills:", num_skills)

    return (
        train_data,
        validation_data,
        test_data,
        num_skills
    )


if __name__ == "__main__":

    train_data, validation_data, test_data, num_skills = (
        load_splits()
    )

    print("\nData loader test successful!")

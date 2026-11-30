import torch
from torch.utils.data import Dataset, DataLoader

from scripts.parquet_data_loader import load_sequences


NUM_SKILLS = 196
MAX_SEQ_LEN = 50
BATCH_SIZE = 32

PAD_INTERACTION = 2 * NUM_SKILLS
PAD_SKILL = NUM_SKILLS


class DKTSequenceDataset(Dataset):

    def __init__(self, sequences, max_len=MAX_SEQ_LEN):

        self.sequences = sequences
        self.max_len = max_len
        self.samples = []

        for student_index, sequence in enumerate(sequences):

            n = len(sequence["skills"])

            for target_index in range(1, n):

                self.samples.append(
                    (student_index, target_index)
                )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        student_index, target_index = self.samples[index]

        sequence = self.sequences[student_index]

        start = max(0, target_index - self.max_len)

        skills = torch.tensor(
            sequence["skills"][start:target_index],
            dtype=torch.long
        )

        correct = torch.tensor(
            sequence["correct"][start:target_index],
            dtype=torch.long
        )

        interaction_ids = skills + correct * NUM_SKILLS

        length = len(interaction_ids)

        padded_interactions = torch.full(
            (self.max_len,),
            PAD_INTERACTION,
            dtype=torch.long
        )

        padded_interactions[:length] = interaction_ids

        mask = torch.zeros(
            self.max_len,
            dtype=torch.bool
        )

        mask[:length] = True

        return {
            "interaction_ids": padded_interactions,

            "target_skill": torch.tensor(
                sequence["skills"][target_index],
                dtype=torch.long
            ),

            "target_correct": torch.tensor(
                sequence["correct"][target_index],
                dtype=torch.float32
            ),

            "time_gap": torch.tensor(
                sequence["same_skill_gaps"][target_index],
                dtype=torch.float32
            ),

            "seen_before": torch.tensor(
                sequence["seen_before"][target_index],
                dtype=torch.bool
            ),

            "student_id": torch.tensor(
                sequence["student_id"],
                dtype=torch.long
            ),

            "length": torch.tensor(
                length,
                dtype=torch.long
            ),

            "mask": mask
        }


def create_dataloaders():

    splits = load_sequences()

    loaders = {}

    for name, sequences in splits.items():

        dataset = DKTSequenceDataset(sequences)

        loaders[name] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(name == "train"),
            num_workers=0
        )

        print(f"{name}: {len(dataset)} samples")

    return loaders


if __name__ == "__main__":

    loaders = create_dataloaders()

    batch = next(iter(loaders["train"]))

    print("\nBatch verification:")

    for key, value in batch.items():

        print(key, ":", value.shape)

    print("\nSequence dataset test successful!")

import torch
import torch.nn as nn


class DKT(nn.Module):

    def __init__(
        self,
        num_skills,
        embedding_dim=64,
        hidden_dim=128
    ):
        super().__init__()

        self.num_skills = num_skills
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        # Encode skill and correctness
        self.embedding = nn.Embedding(
            num_skills * 2,
            embedding_dim
        )

        # Learn knowledge progression
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        # Predict correctness for every skill
        self.fc = nn.Linear(
            hidden_dim,
            num_skills
        )

    def forward(
        self,
        interaction_ids,
        skill_ids=None,
        time_gaps=None,
        student_ids=None
    ):

        # Check interaction IDs
        if torch.any(interaction_ids < 0):
            raise ValueError("Interaction IDs cannot be negative.")

        if torch.any(interaction_ids >= self.num_skills * 2):
            raise ValueError("Interaction ID exceeds embedding range.")

        # Convert interactions into vectors
        embedded = self.embedding(interaction_ids)

        # Learn student knowledge states
        lstm_output, _ = self.lstm(embedded)

        # Baseline predictions
        logits = self.fc(lstm_output)

        return logits

import torch
import torch.nn as nn

from models.dkt_forgetting import ForgettingDKT

from models.forgetting import (
    GlobalForgetting,
    StudentSpecificForgetting,
    SkillSpecificForgetting
)


class WindowDKT(ForgettingDKT):

    def __init__(
        self,
        num_skills=196,
        embedding_dim=64,
        hidden_dim=128,
        mode="none",
        half_life_hours=24
    ):

        super().__init__(
            num_skills=num_skills,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            mode=mode
        )

        self.half_life_hours = half_life_hours

        self.pad_id = 2 * num_skills

        self.embedding = nn.Embedding(
            2 * num_skills + 1,
            embedding_dim,
            padding_idx=self.pad_id
        )

        if mode == "global":

            self.decay = GlobalForgetting(
                half_life_hours=half_life_hours
            )

        elif mode == "student":

            self.decay = StudentSpecificForgetting(
                hidden_dim=hidden_dim,
                half_life_hours=half_life_hours
            )

        elif mode == "skill":

            self.decay = SkillSpecificForgetting(
                num_skills=num_skills,
                half_life_hours=half_life_hours
            )

    def forward(
        self,
        interaction_ids,
        lengths,
        target_skills,
        time_gaps,
        seen_before
    ):

        embedded = self.embedding(interaction_ids)

        lstm_output, _ = self.lstm(embedded)

        batch_indices = torch.arange(
            interaction_ids.size(0),
            device=interaction_ids.device
        )

        hidden = lstm_output[
            batch_indices,
            lengths - 1
        ]

        if self.mode == "none":

            decay = torch.ones_like(time_gaps)

        elif self.mode == "global":

            decay = self.decay(time_gaps)

        elif self.mode == "student":

            decay = self.decay(
                time_gaps, hidden
            )

        elif self.mode == "skill":

            decay = self.decay(
                time_gaps, target_skills
            )

        decay = torch.where(
            seen_before,
            decay,
            torch.ones_like(decay)
        )

        hidden = hidden * decay.unsqueeze(-1)

        logits = self.fc(hidden)

        target_logits = logits.gather(
            1,
            target_skills.unsqueeze(1)
        ).squeeze(1)

        return target_logits
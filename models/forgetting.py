import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def initialize_raw_rate(half_life_hours):

    if half_life_hours <= 0:
        raise ValueError("Half-life must be positive.")

    initial_rate = math.log(2) / half_life_hours

    return math.log(math.expm1(initial_rate))


# Global forgetting
class GlobalForgetting(nn.Module):

    def __init__(self, half_life_hours=24):

        super().__init__()

        initial_raw_rate = initialize_raw_rate(
            half_life_hours
        )

        self.raw_lambda = nn.Parameter(
            torch.tensor(
                initial_raw_rate,
                dtype=torch.float32
            )
        )

    def forward(self, time_gaps):

        time_hours = time_gaps.float() / 60.0

        forgetting_rate = F.softplus(
            self.raw_lambda
        )

        return torch.exp(
            -forgetting_rate * time_hours
        )


# Student-specific forgetting
class StudentSpecificForgetting(nn.Module):

    def __init__(
        self,
        hidden_dim=128,
        half_life_hours=24
    ):

        super().__init__()

        initial_raw_rate = initialize_raw_rate(
            half_life_hours
        )

        self.rate_layer = nn.Linear(
            hidden_dim, 1
        )

        nn.init.zeros_(self.rate_layer.weight)

        nn.init.constant_(
            self.rate_layer.bias,
            initial_raw_rate
        )

    def forward(self, time_gaps, student_history):

        time_hours = time_gaps.float() / 60.0

        forgetting_rate = F.softplus(
            self.rate_layer(student_history)
        ).squeeze(-1)

        return torch.exp(
            -forgetting_rate * time_hours
        )


# Skill-specific forgetting
class SkillSpecificForgetting(nn.Module):

    def __init__(
        self,
        num_skills=196,
        half_life_hours=24
    ):

        super().__init__()

        initial_raw_rate = initialize_raw_rate(
            half_life_hours
        )

        self.raw_lambda = nn.Embedding(
            num_skills, 1
        )

        nn.init.constant_(
            self.raw_lambda.weight,
            initial_raw_rate
        )

    def forward(self, time_gaps, skill_ids):

        time_hours = time_gaps.float() / 60.0

        forgetting_rate = F.softplus(
            self.raw_lambda(skill_ids.long())
        ).squeeze(-1)

        return torch.exp(
            -forgetting_rate * time_hours
        )
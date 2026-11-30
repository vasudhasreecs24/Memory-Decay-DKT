import torch
from .dkt import DKT
from .forgetting import GlobalForgetting, StudentSpecificForgetting, SkillSpecificForgetting


class ForgettingDKT(DKT):
    def __init__(self, num_skills, embedding_dim=64, hidden_dim=128, mode='none'):
        super().__init__(num_skills, embedding_dim, hidden_dim)
        self.mode = mode
        if mode == 'global':
            self.decay = GlobalForgetting()
        elif mode == 'student':
            self.decay = StudentSpecificForgetting(hidden_dim)
        elif mode == 'skill':
            self.decay = SkillSpecificForgetting(num_skills)
        elif mode != 'none':
            raise ValueError('Unknown forgetting mode')

    def forward(self, interaction_ids, skill_ids=None, time_gaps=None, student_ids=None):
        if self.mode == 'none':
            return super().forward(interaction_ids, skill_ids, time_gaps, student_ids)
        if skill_ids is None or time_gaps is None:
            raise ValueError('Target skills and raw minute gaps are required')
        if torch.any(interaction_ids < 0) or torch.any(interaction_ids >= 2*self.num_skills):
            raise ValueError('Invalid interaction ID; padded inputs are not supported yet')
        h, _ = self.lstm(self.embedding(interaction_ids))
        skills = torch.as_tensor(skill_ids, dtype=torch.long, device=h.device)
        gaps = torch.as_tensor(time_gaps, dtype=h.dtype, device=h.device)
        if skills.ndim == 1:
            skills = skills.unsqueeze(0)
        if gaps.ndim == 1:
            gaps = gaps.unsqueeze(0)
        if skills.shape != h.shape[:2] or gaps.shape != h.shape[:2]:
            raise ValueError('Target skills and gaps must match batch and sequence dimensions')
        if torch.any(skills < 0) or torch.any(skills >= self.num_skills):
            raise ValueError('Invalid target skill; padded inputs are not supported yet')
        if not torch.isfinite(gaps).all() or torch.any(gaps < 0):
            raise ValueError('Time gaps must be finite nonnegative minutes')
        if self.mode == 'global':
            factor = self.decay(gaps)
        elif self.mode == 'student':
            factor = self.decay(gaps, h)
        else:
            factor = self.decay(gaps, skills)
        return self.fc(h * factor.unsqueeze(-1))

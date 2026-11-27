
import torch
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.dkt import DKT


def test_model():

    num_skills = 20

    model = DKT(
        num_skills=num_skills,
        embedding_dim=64,
        hidden_dim=128
    )

    # Three student interactions
    interaction_ids = torch.tensor([
        [2, 25, 7, 31]
    ])

    skill_ids = torch.tensor([5, 10, 3])

    time_gaps = [10, 20, 15]

    student_id = 1

    # Forward pass
    logits = model(
        interaction_ids,
        skill_ids=skill_ids,
        time_gaps=time_gaps,
        student_ids=student_id
    )

    print("Output shape:", logits.shape)

    assert logits.shape == (1, 4, num_skills)

    # Check that training gradients work
    loss = logits.mean()
    loss.backward()

    assert model.embedding.weight.grad is not None

    print("Forward pass: PASSED")
    print("Output dimensions: PASSED")
    print("Gradient calculation: PASSED")
    print("Model interface test successful!")


if __name__ == "__main__":
    test_model()

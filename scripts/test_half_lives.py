import torch

from models.forgetting import (
    GlobalForgetting,
    StudentSpecificForgetting,
    SkillSpecificForgetting
)


half_lives = [24, 72, 168, 720]

for half_life in half_lives:

    print(f"\nHalf-life: {half_life} hours")

    # Convert hours into minutes
    gaps = torch.tensor([
        0.0,
        half_life * 60.0,
        half_life * 120.0
    ])

    student_history = torch.zeros(3, 128)

    skill_ids = torch.tensor([0, 1, 2])

    global_model = GlobalForgetting(
        half_life_hours=half_life
    )

    student_model = StudentSpecificForgetting(
        hidden_dim=128,
        half_life_hours=half_life
    )

    skill_model = SkillSpecificForgetting(
        num_skills=196,
        half_life_hours=half_life
    )

    outputs = {
        "Global": global_model(gaps),

        "Student": student_model(
            gaps, student_history
        ),

        "Skill": skill_model(
            gaps, skill_ids
        )
    }

    expected = torch.tensor([
        1.0, 0.5, 0.25
    ])

    for name, output in outputs.items():

        passed = torch.allclose(
            output,
            expected,
            atol=1e-6
        )

        print(name, ":", output.detach().tolist())
        print("Test passed:", passed)

        assert passed, f"{name} test failed."


print("\nAll half-life configuration tests passed!")
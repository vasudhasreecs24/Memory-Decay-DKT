
# DKT Model Interface - Member 2 Handoff

## 1. Model architecture

- Embedding layer
- LSTM layer
- Fully connected output layer
- Binary correctness prediction for each skill

## 2. Input format

The DKT model accepts:

- interaction_ids: encoded skill-answer interactions
- skill_ids: skills associated with the next interactions
- time_gaps: elapsed time before the next interaction
- student_ids: student identifier

## 3. Interaction encoding

interaction_id = skill_id + correctness * num_skills

For example, if num_skills = 20:

- Skill 3, incorrect = 3
- Skill 3, correct = 23

## 4. Output

The model returns logits with shape:

(batch_size, sequence_length, num_skills)

Use the logits corresponding to the next skill to predict
the next answer.

## 5. Forgetting integration

The baseline currently does not apply forgetting.

Member 3 should implement:

1. No forgetting
2. Global forgetting
3. Student-specific forgetting
4. Skill-specific forgetting

Suggested decay function:

F = exp(-lambda * delta_t)

The forgetting mechanism should modify the relevant
knowledge representation before prediction.

## 6. Important constraints

- Preserve the existing baseline model.
- Use the same student and skill mappings across splits.
- Do not use the next answer as an input before predicting it.
- Apply the same evaluation protocol to all four approaches.
- Save separate checkpoints for each approach.

## 7. Current status

Baseline DKT works with synthetic data.
Real ASSISTments training is pending.

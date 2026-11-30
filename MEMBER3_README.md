# Member 3 — Forgetting Mechanisms and DKT Integration

## 1. Project Title

Memory Decay Granularity in Deep Knowledge Tracing

## 2. Objective

To implement and evaluate different granularities of exponential forgetting in Deep Knowledge Tracing (DKT) and investigate whether personalized forgetting improves student next-response prediction.

## 3. Member 3 Responsibilities

- Implementation of global forgetting.
- Implementation of student-specific forgetting.
- Implementation of skill-specific forgetting.
- Integration of forgetting mechanisms with the DKT architecture.
- Verification of forward propagation, gradient flow and parameter learning.
- Half-life tuning and time-gap analysis.
- Training and evaluation of all four model variants.
- Visualization and analysis of experimental results.

## 4. Dataset

ASSISTments 2012–2013 Dataset

| Parameter | Value |
|---|---:|
| Cleaned interactions | 700,033 |
| Total students | 26,390 |
| Unique skills | 196 |
| Students excluded due to single interactions | 2,559 |
| Training students | 19,057 |
| Validation students | 2,385 |
| Test students | 2,389 |
| Training samples | 541,632 |
| Validation samples | 66,038 |
| Test samples | 65,973 |
| Maximum sequence length | 50 |

Student-wise splitting was used to prevent student overlap between training, validation and testing.

Time gaps were calculated using the elapsed time since the previous interaction with the same skill.

## 5. Forgetting Mechanisms

### 5.1 No Forgetting

Standard DKT without an explicit memory decay mechanism. This serves as the baseline for comparison.

### 5.2 Global Forgetting

A single trainable forgetting rate is shared across all students and skills.

### 5.3 Student-Specific Forgetting

A trainable linear layer estimates the forgetting rate using the student's LSTM hidden representation.

The forgetting rate is history-dependent rather than a fixed parameter associated with a student ID. This allows the model to generate rates for previously unseen students.

### 5.4 Skill-Specific Forgetting

A trainable embedding layer stores a separate forgetting rate for each of the 196 skills.

## 6. Mathematical Formulation

Exponential decay:

D(t) = exp(-λt)

Where:

- D(t): decay factor.
- λ: trainable forgetting rate.
- t: elapsed same-skill time gap in hours.

The Softplus function ensures that forgetting rates remain positive.

The initial forgetting rate is calculated as:

λ = ln(2) / half-life

The decay factor scales the final valid LSTM hidden representation before next-response prediction.

For previously unseen skills, the decay factor is set to 1.

## 7. Model Architecture

Input interaction sequence → Embedding layer → LSTM → Forgetting mechanism → Fully connected layer → Target skill prediction.

The forgetting mechanism modifies the representation used for prediction without directly modifying the recurrent LSTM state.

## 8. Half-Life Tuning

Four initial half-life configurations were evaluated:

- 24 hours
- 72 hours
- 168 hours
- 720 hours

A total of 13 preliminary experiments were conducted, including the no-forgetting baseline.

The 720-hour initialization achieved the highest preliminary validation AUC within each forgetting variant and was selected as the common initialization for full training.

## 9. Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 32 |
| Embedding dimension | 64 |
| Hidden dimension | 128 |
| Maximum epochs | 10 |
| Early stopping patience | 3 |
| Initial half-life | 720 hours |
| Random seed | 42 |
| Loss function | BCEWithLogitsLoss |
| Checkpoint selection | Validation Log Loss |
| Device | CPU |

All four models used the same initial backbone weights and dataset splits.

All models achieved their best validation Log Loss at Epoch 2.

## 10. Final Held-Out Test Results

| Metric | No Forgetting | Global | Student-Specific | Skill-Specific |
|---|---:|---:|---:|---:|
| AUC | 0.680539 | 0.679760 | 0.680748 | 0.678563 |
| Accuracy | 0.709002 | 0.708669 | 0.709032 | 0.708881 |
| RMSE | 0.440959 | 0.441088 | 0.440998 | 0.441461 |
| Log Loss | 0.573276 | 0.573549 | 0.573398 | 0.574234 |
| MAE | 0.385876 | 0.386139 | 0.385946 | 0.388012 |
| Precision | 0.727572 | 0.726811 | 0.727637 | 0.728204 |
| Recall | 0.925178 | 0.926539 | 0.925069 | 0.923138 |
| F1 Score | 0.814562 | 0.814611 | 0.814560 | 0.814165 |
| Balanced Accuracy | 0.575590 | 0.574212 | 0.575707 | 0.576654 |
| Error Rate | 0.290998 | 0.291331 | 0.290968 | 0.291119 |

Student-specific forgetting achieved the highest overall test AUC and accuracy. However, the improvements over the baseline were marginal.

The no-forgetting model achieved the lowest RMSE, MAE and Log Loss.

## 11. Time-Gap-Based Analysis

| Time Gap | No Forgetting | Global | Student-Specific | Skill-Specific |
|---|---:|---:|---:|---:|
| Unseen skill | 0.682268 | 0.681343 | 0.682947 | 0.681827 |
| 0–1 hour | 0.681398 | 0.679839 | 0.681944 | 0.681693 |
| 1–24 hours | 0.652164 | 0.647098 | 0.642179 | 0.643969 |
| 1–7 days | 0.652205 | 0.661603 | 0.655018 | 0.657021 |
| 7–30 days | 0.677333 | 0.678117 | 0.676915 | 0.676506 |
| Above 30 days | 0.682524 | 0.679672 | 0.680036 | 0.665763 |

All three forgetting mechanisms improved AUC for time gaps of 1–7 days.

Global forgetting achieved the largest improvement in this interval, with an absolute AUC improvement of 0.009398.

No forgetting mechanism consistently outperformed the baseline across all time-gap categories.

## 12. Learned Forgetting Parameters

### Global Forgetting

- Initial rate: 0.000962704
- Learned rate: 0.000030618
- Learned half-life: 943.29 days
- Reduction in forgetting rate: approximately 96.82%

### Skill-Specific Forgetting

- Number of skill rates: 196
- Mean forgetting rate: 0.000615555
- Minimum half-life: 23.07 days
- Maximum half-life: 275.26 days
- Mean half-life: 63.92 days

### Student-Specific Forgetting

- Validation students analysed: 2,189
- History-dependent rate estimates: 45,118
- Mean forgetting rate: 0.000017700
- Median forgetting rate: 0.000007419
- Median half-life: 3,892.84 days

The global and student-specific models learned substantially weaker forgetting than their initial configurations.

These parameters represent learned model behaviour and should not be interpreted as directly measured human memory retention.

## 13. Implementation Files

| File | Purpose |
|---|---|
| models/forgetting.py | Three trainable forgetting mechanisms |
| models/dkt_forgetting.py | Forgetting integration with DKT |
| models/window_dkt.py | Window-based DKT prediction |
| scripts/parquet_data_loader.py | Actual dataset loading and gap calculation |
| scripts/sequence_dataset.py | Sequence windows and batch preparation |
| scripts/test_window_dkt.py | Forward and gradient verification |
| scripts/train_forgetting.py | Preliminary training |
| scripts/inspect_forgetting.py | Preliminary parameter inspection |
| scripts/analyse_time_gaps.py | Time-gap distribution analysis |
| scripts/compare_half_lives.py | Initial half-life comparison |
| scripts/test_half_lives.py | Configurable half-life verification |
| scripts/tune_half_lives.py | Half-life tuning experiments |
| scripts/train_full.py | Full training and early stopping |
| scripts/evaluate_full.py | Held-out test evaluation |
| scripts/analyse_gap_performance.py | Time-gap subgroup evaluation |
| scripts/inspect_final_parameters.py | Final parameter inspection |
| scripts/generate_final_graphs.py | Experimental visualizations |

## 14. Execution Commands

Run the following commands from the project root with the required Python environment activated.

```powershell
python -B scripts/parquet_data_loader.py
python -B -m scripts.sequence_dataset
python -B -m scripts.test_window_dkt
python -B -m scripts.test_half_lives
python -B -m scripts.tune_half_lives
python -B -m scripts.train_full
python -B -m scripts.evaluate_full
python -B -m scripts.analyse_gap_performance
python -B -m scripts.inspect_final_parameters
python -B -m scripts.generate_final_graphs
```

Checkpoint inspection and evaluation should only load trusted, locally generated checkpoints.

## 15. Generated Visualizations

Thirteen graphs were generated and stored in `results/graphs`.

These include model performance comparisons, training and validation loss curves, half-life tuning results, time-gap comparisons, forgetting curves, parameter distributions and confusion matrices.

## 16. Limitations

- Only exponential forgetting was implemented.
- Experiments were conducted using a single random seed.
- Statistical significance of the performance differences has not been established.
- Student-specific rates depend on interaction history rather than fixed student identities.
- The dataset does not distinguish actual forgetting from guessing, careless mistakes or temporary retrieval failure.
- Learned half-lives are predictive model parameters, not biological memory measurements.
- Time-gap subgroup analysis is exploratory.
- Generalization to other datasets and student populations remains unverified.
- The 720-hour initialization was selected using preliminary tuning rather than exhaustive full-scale experiments.

## 17. Future Scope

- Combined student-and-skill-specific forgetting.
- Comparison with power-law and logarithmic forgetting.
- Separate short-term and long-term forgetting mechanisms.
- Multiple random seeds and statistical significance testing.
- Evaluation across additional educational datasets.
- Collection of controlled assessment data to investigate retrieval failure and actual forgetting.

## 18. Conclusion

All four DKT variants were successfully implemented, trained and evaluated using the ASSISTments dataset.

Student-specific forgetting achieved the highest overall test AUC, although its improvement over the baseline was marginal.

Time-gap analysis demonstrated that forgetting mechanisms can improve predictions under specific conditions, particularly for intervals of 1–7 days.

The results suggest that the effectiveness of explicit memory decay depends on its strength, granularity and the interaction time gap. Personalized forgetting does not automatically guarantee improved prediction performance.

The implementation provides a foundation for further investigation into adaptive memory decay in Deep Knowledge Tracing.
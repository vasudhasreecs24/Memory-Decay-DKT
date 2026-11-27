
# Member 2 - Baseline DKT

## Project
Adaptive Short-Term and Long-Term Forgetting Parameter Estimation in Deep Knowledge Tracing.

## Completed Work
- DKT architecture using PyTorch LSTM
- Student interaction data loader
- Train, validation and test splitting
- Model training with early stopping
- Model checkpoint saving
- AUC, Accuracy and RMSE evaluation
- Model interface for forgetting integration

## Files
- dkt.py: DKT architecture
- data_loader.py: Data loading and splitting
- train.py: Training pipeline
- evaluate.py: Test evaluation
- test_model.py: Model interface testing
- MODEL_INTERFACE.md: Integration instructions

## Environment
Python 3.12
PyTorch
Pandas
NumPy
Scikit-learn

## Commands

Run training:
python scripts/train.py

Run evaluation:
python scripts/evaluate.py

Run interface test:
python scripts/test_model.py

## Current Status
Synthetic data pipeline tested successfully.

Real ASSISTments 2012 integration and final
baseline results are pending processed dataset delivery.

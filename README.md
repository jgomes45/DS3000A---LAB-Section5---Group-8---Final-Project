# Heart Failure Prediction – DS3000 Project (Group 8)

## Problem
Predict whether a patient has heart disease (`HeartDisease` = 1) from 11 routine clinical features. We compare seven models (Dummy, Logistic Regression, KNN, Decision Tree, XGBoost, MLP, 1D-CNN) under one fixed train/validation/test split. The final model, XGBoost, was selected on validation F1 and evaluated once on the held-out test set (test F1 = 0.894).

## Dataset
Heart Failure Prediction Dataset by fedesoriano (Kaggle):
https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

918 patients, 11 features, binary target. A copy of `heart.csv` is included in this repository.

## Repository contents
- `HeartFailurePrediction.ipynb` – the full project notebook (Stages 1–3), with outputs
- `heart.csv` – the dataset
- `requirements.txt` – Python packages needed
- `models/stage2_final_model.joblib` – the saved final XGBoost model (checkpoint)
- `stage2_hpo_trials.csv`, `stage2_comparison.csv` – saved Stage 2 tuning and comparison results

## Setup
The notebook was developed in Google Colab (Python 3.13). To run it locally instead:

```
pip install -r requirements.txt
```

## Data placement
- **Colab:** upload `heart.csv` using the Files panel (left sidebar) so it appears at `/content/heart.csv`.
- **Locally:** keep `heart.csv` in the same folder as the notebook; the loading cell already reads `"heart.csv"`.

## Run order
Run the notebook top to bottom (Runtime → Run all):
1. Data loading, cleaning and exploratory plots
2. Train/validation/test split (60/20/20, stratified, seed 42)
3. Stage 1 baselines: Dummy, Logistic Regression, KNN
4. Stage 2 models and tuning: MLP, Decision Tree, XGBoost; final model selection; checkpoint saved to `models/stage2_final_model.joblib`
5. Stage 3: 1D-CNN, final test evaluation, uncertainty, robustness and subgroup analysis
6. Smoke test: reloads the saved model and checks it reproduces the test predictions

## Expected runtime
- **Dependency installation:** `pip install -r requirements.txt` may take several minutes on first setup, depending on download speed and platform.
- **Notebook execution:** under one minute in our run on an NVIDIA GeForce RTX 5070; actual time depends on hardware. PyTorch uses CUDA when available and falls back to CPU, which may take longer.

## Final commit
The final commit hash is listed in our OWL submission.

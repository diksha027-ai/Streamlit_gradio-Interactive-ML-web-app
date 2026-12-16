# Titanic Survival Estimate — InternCircle Project 05

A small Streamlit app that wraps the Project 04 Titanic decision tree in simple input widgets and displays an estimated survival probability.

**Prediction:** Given ticket class, sex, age, and fare, the app shows the model's estimated chance of survival.

## How the model was trained

The training script loads the Titanic passenger list with `seaborn.load_dataset("titanic")`, keeps `survived`, `pclass`, `sex`, `age`, and `fare`, drops rows with missing values, and encodes female as 1 and male as 0. It uses the Project 04 split (`test_size=0.2`, `random_state=42`, stratified by survival) and a decision tree with `max_depth=4` and `random_state=42`. The fitted model and its training details are saved as `model.joblib` and `model_info.json`.

## Limitations

This is an educational example, not advice or a reliable prediction about any individual. It uses only four features and a shallow tree, so its probability values come from a limited set of leaf groups. Historical passenger data can contain bias and does not represent everyone. The app collects no personal data.

## Run locally

Use Python **3.13.18** (the version used to train the included model), then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model

```bash
pip install -r requirements-train.txt
python train_model.py
```

The training script downloads the seaborn Titanic dataset when it runs.

## Project files

- `app.py` — Streamlit interface and prediction
- `train_model.py` — trains and saves the decision tree
- `test_app.py` — checks app behavior and prediction ordering
- `model.joblib` — saved model used by the app
- `model_info.json` — training and evaluation details shown in the app
- `requirements.txt` — pinned app dependencies
- `requirements-train.txt` — app and training dependencies
- `screenshots/prediction.png` — screenshot location
- `LICENSE` — repository license

**Live app:** <ADD LINK AFTER DEPLOYING>

**Screenshot:** `screenshots/prediction.png`


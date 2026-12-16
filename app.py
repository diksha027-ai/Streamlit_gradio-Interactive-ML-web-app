from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
APP_FOLDER = Path(__file__).resolve().parent
MODEL_PATH = APP_FOLDER / "model.joblib"
INFO_PATH = APP_FOLDER / "model_info.json"

st.set_page_config(page_title="Titanic Survival Estimate", page_icon="🚢")
st.title("Titanic Survival Estimate")
st.write("An educational model that gives a rough estimate from a few passenger details.")

if not MODEL_PATH.is_file():
    st.error("The saved model file (model.joblib) is missing. Add it to the project folder and try again.")
    st.stop()

if not INFO_PATH.is_file():
    st.error("The model details file (model_info.json) is missing. Add it to the project folder and try again.")
    st.stop()


@st.cache_resource
def load_model(path: str):
    # The path is passed in so Streamlit can cache the model for this app file.
    return joblib.load(path)


try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"The saved model could not be loaded. Check the installed package versions. Details: {exc}")
    st.stop()

try:
    model_info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
except Exception as exc:
    st.error(f"The model details could not be read. Please check model_info.json. Details: {exc}")
    st.stop()

if list(getattr(model, "feature_names_in_", [])) != FEATURES:
    st.error("This model expects a different set or order of inputs. Please retrain it with train_model.py.")
    st.stop()

st.subheader("Passenger details")
pclass = st.selectbox(
    "Ticket class", [1, 2, 3], format_func=lambda value: f"{value}{'st' if value == 1 else 'nd' if value == 2 else 'rd'} class",
    help="Choose the passenger's ticket class.",
)
sex_label = st.radio(
    "Sex", ["Female", "Male"], horizontal=True,
    help="Choose female or male, as represented in the training data.",
)
age = st.slider("Age", 1, 80, 30, help="Choose an age from 1 to 80 years.")
fare = st.slider("Fare paid", 0, 520, 30, help="Choose a ticket fare from 0 to 520.")

if st.button("Predict", type="primary"):
    try:
        sex_value = 1 if sex_label == "Female" else 0
        # Build inputs in the same order used to train the saved model.
        passenger = pd.DataFrame(
            [[pclass, sex_value, age, fare]], columns=FEATURES
        )
        if passenger.isna().any().any() or not passenger.apply(
            lambda column: pd.to_numeric(column, errors="coerce").notna().all()
        ).all():
            raise ValueError("Please choose valid values for every input.")

        chance = float(model.predict_proba(passenger)[0][1])
        st.metric("Estimated chance of survival", f"{chance:.1%}")
        st.progress(chance)
        leaning = "survived" if chance >= 0.5 else "did not survive"
        st.write(f"The model leans towards **{leaning}** for these details; it cannot know what happened to an individual passenger.")
    except Exception as exc:
        st.error(f"A prediction could not be made. Check the passenger inputs and saved model. Details: {exc}")
        st.stop()

with st.expander("About this model"):
    st.write(
        f"This is a decision tree with depth {model_info['max_depth']}. "
        f"It learned from {model_info['rows_used']:,} rows in the Titanic passenger list. "
        f"On {model_info['test_rows']:,} held-out passengers it did not train on, "
        f"test accuracy was {model_info['test_accuracy']:.1%}."
    )
    st.write(
        "This is an educational example, not advice. Estimates are rough: a depth-4 "
        "tree can produce only a limited set of probability values. This app collects "
        "no personal data and has no name, email, or free-text fields."
    )

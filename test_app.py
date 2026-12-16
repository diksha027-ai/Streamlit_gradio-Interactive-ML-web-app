from pathlib import Path

import joblib
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app.py"
MODEL = ROOT / "model.joblib"
FEATURES = ["pclass", "sex", "age", "fare"]


def run_app():
    return AppTest.from_file(str(APP)).run(timeout=30)


def test_app() -> None:
    first = run_app()
    assert not first.exception, first.exception
    first.selectbox[0].set_value(1)
    first.radio[0].set_value("Female")
    first.slider[0].set_value(30)
    first.slider[1].set_value(80)
    first.button[0].click()
    first.run(timeout=30)
    assert not first.exception, first.exception
    assert any(metric.label == "Estimated chance of survival" for metric in first.metric)
    first_chance = float(first.metric[0].value.rstrip("%"))

    second = run_app()
    second.selectbox[0].set_value(3)
    second.radio[0].set_value("Male")
    second.slider[0].set_value(25)
    second.slider[1].set_value(8)
    second.button[0].click()
    second.run(timeout=30)
    assert not second.exception, second.exception
    assert any(metric.label == "Estimated chance of survival" for metric in second.metric)
    second_chance = float(second.metric[0].value.rstrip("%"))
    assert second_chance < first_chance, (first_chance, second_chance)

    model = joblib.load(MODEL)
    assert list(model.feature_names_in_) == FEATURES

    # Restore the file in a finally block, then clear the cached model.
    hidden_model = MODEL.with_name("model.joblib.temporarily-hidden")
    try:
        MODEL.rename(hidden_model)
        missing = run_app()
        assert not missing.exception, missing.exception
        assert any("model.joblib" in item.value for item in missing.error)
    finally:
        if hidden_model.exists():
            hidden_model.rename(MODEL)
        st.cache_resource.clear()

    print(f"PASS: first chance {first_chance:.1f}%, second chance {second_chance:.1f}%")
    print("PASS: missing model message, app startup, and feature order")


if __name__ == "__main__":
    test_app()

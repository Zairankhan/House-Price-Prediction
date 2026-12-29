"""Run with: python -m streamlit run app.py"""
from pathlib import Path
from math import isfinite

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Ames | House price prediction", page_icon="🏠")
st.title("House price prediction")
st.caption("Ames, Iowa · Historical sale prices in US dollars · Educational estimate")

# 1. Load only the model you trained and saved in your own notebook.
model_file = Path(__file__).with_name("house_price_model.joblib")
if not model_file.is_file():
    st.error("Place app.py in the same folder as house_price_model.joblib, then reload.")
    st.stop()

try:
    model = joblib.load(model_file)
except Exception as error:
    st.error("Could not load the model. Use the same Python environment as your notebook.")
    st.code(str(error))
    st.stop()

# 2. Collect all four inputs before running the prediction.
with st.form("house_details"):
    left, right = st.columns(2)
    with left:
        area = st.number_input("Living area (sq ft)", 334, 5642, 2000, step=1,
                               help="Above-ground living space, excluding the basement.")
        quality = st.slider("Construction quality", 1, 10, 8,
                            help="Materials and finish, from 1 (very poor) to 10 (excellent).")
    with right:
        year = st.number_input("Year built", 1872, 2010, 2010, step=1,
                               help="Original construction year in the historical dataset.")
        garage = st.slider("Garage capacity (cars)", 0, 4, 2)
    predict = st.form_submit_button("Predict price", type="primary", width="stretch")

# 3. Use the same column names and order as the training DataFrame.
if predict:
    house = pd.DataFrame({
        "GrLivArea": [area],
        "OverallQual": [quality],
        "YearBuilt": [year],
        "GarageCars": [garage],
    })

    if list(getattr(model, "feature_names_in_", [])) != list(house.columns):
        st.error("Check that your saved model uses GrLivArea, OverallQual, YearBuilt and GarageCars in that order.")
        st.stop()

    price = float(model.predict(house)[0])
    if not isfinite(price) or price <= 0:
        st.warning("This combination produced an invalid estimate. Try another set of inputs.")
        st.stop()

    # 4. Compare with the last estimate during this session.
    previous = st.session_state.get("previous_price")
    change = None
    if previous is not None:
        difference = round(price, 2) - round(previous, 2)
        sign = "+" if difference >= 0 else "-"
        change = f"{sign}${abs(difference):,.2f} vs previous estimate"
    st.metric("Estimated sale price (USD)", f"${price:,.2f}",
              delta=change, delta_color="off", border=True)
    st.caption(f"Last estimate for {area:,} sq ft · Quality {quality}/10 · Built in {year} · Garage spaces: {garage}")
    st.session_state["previous_price"] = price

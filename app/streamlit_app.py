"""
Streamlit demo for the support ticket classifier.

Type a support message and the app shows the predicted routing category and the
model's confidence across all categories. Uses the TF-IDF + Logistic Regression
baseline because it is small and loads instantly, which is what you want for a
live demo.
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.predict import load_baseline, predict_one  # noqa: E402

st.set_page_config(page_title="Support Ticket Classifier", page_icon="🎫")


@st.cache_resource
def get_model():
    return load_baseline()


st.title("Support Ticket Classifier")
st.write(
    "Paste a customer support message and the model predicts which team it "
    "should be routed to. Trained on five categories: Billing, Technical, "
    "Account, Shipping and Complaint."
)

examples = {
    "— pick an example —": "",
    "Billing": "I was charged twice this month, please refund the extra payment.",
    "Technical": "The app keeps crashing every time I try to log in.",
    "Account": "I forgot my password and the reset email never arrives.",
    "Shipping": "My order still hasn't arrived after 10 days.",
    "Complaint": "This is the third time I've contacted you and nobody has helped.",
}

choice = st.selectbox("Try an example", list(examples))
default = examples[choice]
text = st.text_area("Support message", value=default, height=120)

if st.button("Classify", type="primary") and text.strip():
    model = get_model()
    pred, probs = predict_one(model, text)
    st.subheader(f"Predicted team: {pred}")

    df = (pd.DataFrame({"category": list(probs), "confidence": list(probs.values())})
          .sort_values("confidence", ascending=False)
          .set_index("category"))
    st.bar_chart(df)
    st.caption("Confidence across all five categories.")

st.divider()
st.caption(
    "Demo project by Harry Lloyd. Baseline model: TF-IDF + Logistic Regression. "
    "See the GitHub repo for the full pipeline and a DistilBERT comparison."
)

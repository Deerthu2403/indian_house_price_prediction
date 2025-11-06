import streamlit as st
import pickle
import pandas as pd

# 🎥 Add background video using HTML + CSS
video_url = "https://www.pexels.com/download/video/18857935/"  # <-- replace with your video path or URL

st.markdown(
    f"""
    <style>
    .stApp {{
        background: transparent;
    }}
    #video-background {{
        position: fixed;
        right: 0;
        bottom: 0;
        min-width: 100%;
        min-height: 100%;
        z-index: -1;
        object-fit: cover;
    }}
    h1, h2, h3, h4, label, .stMarkdown, .stNumberInput, .stSelectbox, .stButton button {{
        color: white !important;
    }}
    .stButton button {{
        background-color: #ff7e5f;
        border-radius: 10px;
        font-weight: bold;
        height: 3em;
        width: 100%;
    }}
    .stButton button:hover {{
        background-color: #A52A2A;
        color: maroon !important;
    }}
    </style>

    <video autoplay loop muted id="video-background">
        <source src="{video_url}" type="video/mp4">
    </video>
    """,
    unsafe_allow_html=True
)

# Load trained model and column names
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.title("🏠 Price My House")

# User inputs
area_sqft = st.number_input("Area (sqft)", min_value=500, max_value=10000, step=100)
bhk = st.number_input("BHK", min_value=1, max_value=10, step=1)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, step=1)
location = st.selectbox("Location", [col.replace("location_", "") for col in columns if "location_" in col])

# Prepare input data
data = pd.DataFrame([[area_sqft, bhk, bathrooms] + [0]*(len(columns)-3)], columns=columns)
if f"location_{location}" in data.columns:
    data[f"location_{location}"] = 1

# Predict
if st.button("Predict Price"):
    price = model.predict(data)[0]
    st.success(f"💰 Predicted Price: ₹ {price:,.2f}")

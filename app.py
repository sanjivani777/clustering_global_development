import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import pycountry

# -------------------------------------------------------
# Load dataset & model
# -------------------------------------------------------
full_data = pd.read_csv("clustered_output.csv")
model = pickle.load(open("kmeans_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# -------------------------------------------------------
# Features used for ML model
# -------------------------------------------------------
FEATURES = [
 'Birth Rate', 'Business Tax Rate', 'CO2 Emissions', 'Days to Start Business',
 'Ease of Business', 'Energy Usage', 'GDP', 'Health Exp % GDP',
 'Health Exp/Capita', 'Hours to do Tax', 'Infant Mortality Rate',
 'Internet Usage', 'Lending Interest', 'Life Expectancy Female',
 'Life Expectancy Male', 'Mobile Phone Usage', 'Number of Records',
 'Population 0-14', 'Population 15-64', 'Population 65+',
 'Population Total', 'Population Urban', 'Tourism Inbound',
 'Tourism Outbound'
]

# -------------------------------------------------------
# Country → feature values dictionary
# -------------------------------------------------------
country_data = {
    row["Country"]: [row[col] for col in FEATURES]
    for _, row in full_data.iterrows()
}
country_list = sorted(country_data.keys())

# -------------------------------------------------------
# Sidebar
# -------------------------------------------------------
st.sidebar.title("🌍 Global Development Clustering App")
st.sidebar.success("Model & Scaler Loaded Successfully")

st.sidebar.subheader("🔍 Search Country")
search_input = st.sidebar.text_input("Type country name")

filtered = [c for c in country_list if search_input.lower() in c.lower()] if search_input else country_list

country_choice = st.sidebar.selectbox("Select Country", ["None"] + filtered)

# Show flag
if country_choice != "None":
    try:
        country_obj = pycountry.countries.get(name=country_choice)
        if country_obj:
            flag_url = f"https://flagsapi.com/{country_obj.alpha_2.upper()}/flat/64.png"
            st.sidebar.image(flag_url, width=80)
    except:
        st.sidebar.write("Flag not found")

# -------------------------------------------------------
# Main Layout
# -------------------------------------------------------
st.title("🌎 Global Development Clustering")
st.write("Predict a country’s development cluster using a trained KMeans model.")
st.divider()

st.subheader("📌 Enter or Auto-Fill Indicators")

# Auto-fill if country is selected
auto_values = country_data.get(country_choice, None)

# -------------------------------------------------------
# ⭐ AUTO-RESPONSIVE LAYOUT (no fixed number of columns)
# -------------------------------------------------------

# Streamlit decides columns automatically based on width
def responsive_columns(items, max_per_row=4):
    """
    Creates responsive columns:
    - On wide screens → 4 items per row
    - On medium screens → 2–3 per row
    - On mobile → 1 per row
    """
    cols = st.columns(max_per_row)
    for idx, item in enumerate(items):
        yield cols[idx % max_per_row]

user_inputs = []

# Generate responsive columns for all indicators
for col, feature in zip(responsive_columns(FEATURES), FEATURES):
    default_val = float(auto_values[FEATURES.index(feature)]) if auto_values else 0.0
    with col:
        val = st.number_input(feature, value=default_val)
        user_inputs.append(val)

# Convert input to dataframe
input_df = pd.DataFrame([user_inputs], columns=FEATURES)

# -------------------------------------------------------
# Prediction
# -------------------------------------------------------
st.divider()
if st.button("🔍 Predict Development Cluster"):
    scaled = scaler.transform(input_df)
    pred = int(model.predict(scaled)[0])

    st.success(f"🌟 This country belongs to **Cluster {pred}**")

    meanings = {
        0: "Highly Developed Nations",
        1: "Developing Countries",
        2: "Underdeveloped / Low Indicators",
        3: "Mixed-Growth Economies"
    }

    st.info(f"### 📘 Cluster Meaning:\n**Cluster {pred}: {meanings[pred]}**")


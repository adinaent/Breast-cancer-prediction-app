import streamlit as st
import pickle
import pandas as pd
import numpy as np


def get_clean_data():
    data = pd.read_csv("data/data.csv")

    data = data.drop(['Unnamed: 32', 'id'], axis=1)

    data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})

    return data


def add_input_boxes():
    st.header("Cell Nuclei Measurements")

    data = get_clean_data()

    input_labels = [
        ("Radius (mean)", "radius_mean"),
        ("Texture (mean)", "texture_mean"),
        ("Perimeter (mean)", "perimeter_mean"),
        ("Area (mean)", "area_mean"),
        ("Smoothness (mean)", "smoothness_mean"),
        ("Compactness (mean)", "compactness_mean"),
        ("Concavity (mean)", "concavity_mean"),
        ("Concave points (mean)", "concave points_mean"),
        ("Symmetry (mean)", "symmetry_mean"),
        ("Fractal dimension (mean)", "fractal_dimension_mean"),
        ("Radius (se)", "radius_se"),
        ("Texture (se)", "texture_se"),
        ("Perimeter (se)", "perimeter_se"),
        ("Area (se)", "area_se"),
        ("Smoothness (se)", "smoothness_se"),
        ("Compactness (se)", "compactness_se"),
        ("Concavity (se)", "concavity_se"),
        ("Concave points (se)", "concave points_se"),
        ("Symmetry (se)", "symmetry_se"),
        ("Fractal dimension (se)", "fractal_dimension_se"),
        ("Radius (worst)", "radius_worst"),
        ("Texture (worst)", "texture_worst"),
        ("Perimeter (worst)", "perimeter_worst"),
        ("Area (worst)", "area_worst"),
        ("Smoothness (worst)", "smoothness_worst"),
        ("Compactness (worst)", "compactness_worst"),
        ("Concavity (worst)", "concavity_worst"),
        ("Concave points (worst)", "concave points_worst"),
        ("Symmetry (worst)", "symmetry_worst"),
        ("Fractal dimension (worst)", "fractal_dimension_worst"),
    ]

    input_dict = {}

    # Create 10 rows with 3 input boxes each (30 total)
    for i in range(0, len(input_labels), 3):
        cols = st.columns(3)
        for j in range(3):
            if i + j < len(input_labels):
                label, key = input_labels[i + j]
                with cols[j]:
                    input_dict[key] = st.number_input(
                        label,
                        min_value=float(0),
                        max_value=float(data[key].max()),
                        value=float(data[key].mean()),
                        step=0.1
                    )

    return input_dict


def add_predictions(input_data):
    model = pickle.load(open("model/model.pkl", "rb"))
    scaler = pickle.load(open("model/scaler.pkl", "rb"))

    input_array = np.array(list(input_data.values())).reshape(1, -1)

    input_array_scaled = scaler.transform(input_array)

    prediction = model.predict(input_array_scaled)

    st.subheader("Cell Cluster Prediction")

    if prediction[0] == 0:
        st.write("<span class='diagnosis benign'>Benign</span>", unsafe_allow_html=True)
    else:
        st.write("<span class='diagnosis malicious'>Malignant</span>", unsafe_allow_html=True)

    st.write(f"Probability of being benign: {model.predict_proba(input_array_scaled)[0][0]:.3f}")
    st.write(f"Probability of being malignant: {model.predict_proba(input_array_scaled)[0][1]:.3f}")

    st.write("This app assists medical professionals in diagnosis but should not replace professional judgment.")


def main():
    st.set_page_config(
        page_title="Breast Cancer Predictor",
        page_icon=":female-doctor:",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    with open("assets/style.css") as f:
        st.markdown("<style>{}</style>".format(f.read()), unsafe_allow_html=True)

    # Title section
    st.title("Breast Cancer Predictor")
    st.write("This app predicts whether a breast mass is benign or malignant based on cell nuclei measurements.")

    # Main content columns
    col1, col2 = st.columns([1, 2])

    with col1:
        # Placeholder for prediction - will be filled after inputs
        st.subheader("Prediction Results")
        st.write("Adjust the measurements on the right to see predictions.")

    with col2:
        input_data = add_input_boxes()

    # Update prediction after getting inputs
    with col1:
        if 'input_data' in locals():
            add_predictions(input_data)


if __name__ == '__main__':
    main()
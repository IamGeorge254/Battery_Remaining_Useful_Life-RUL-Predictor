import plotly.graph_objects as go
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ----- Load Dataset -----
def get_data():
    try:
        df = pd.read_csv("Data/my_data.csv")
        return df
    except FileNotFoundError:
        st.error("Dataset not found! Please check if 'clean_data.csv' is in the dataset folder.")
        return pd.DataFrame()
    
# ----- Sidebar Title -----
def add_sidebar():
    st.sidebar.header("Adjust Features")
    data = get_data()

    # ---- Column names ----
    slider_labels = [
        ("Discharge_time_(s)", "Discharge Time (s)"),
        ("Decrement_3.6-3.4V_(s)", "Decrement 3.6-3.4V (s)"),
        ("Max_Voltage_Discharge_V", "Max. Voltage Dischar. (V)"),
        ("min_voltage_charge_V", "Min. Voltage Charg. (V)"),
        ("Time_at_4.15V_s", "Time at 4.15V (s)"),
    ]

    input_dict = {}
    # Loop through each label to create sliders
    for label, key in slider_labels:
        input_dict[key] = st.sidebar.slider(
            label,
            min_value = float(data[key].min()),
            max_value = float(data[key].max()),
            value=float(data[key].mean())     # Default value
        )
    return input_dict

# --- Getting scaled values for my Bar Chart ---
def get_scaled_values(input_dict):
    data = get_data()
    # Remove Diagnosis column
    X = data.drop(['RUL'], axis=1)
    
    scaled_dict = {}  # What we are returning
    for key, value in input_dict.items():
        max_val = X[key].max()
        min_val = X[key].min()
        scaled_value = (value - min_val) / (max_val - min_val)
        scaled_dict[key] = scaled_value
    return scaled_dict


# -------- Creating our bar chart --------
def get_bar_chart(input_data):
    # Adding scaled values to our bar chart
    input_data = get_scaled_values(input_data)

    categories = [
        'Discharge Time (s)', 'Decrement 3.6-3.4V (s)', 'Max. Voltage Dischar. (V)',
        'Min. Voltage Charg. (V)', 'Time at 4.15V (s)'
    ]

    # Preparing data for bar chart
    values = [
        input_data['Discharge Time (s)'], 
        input_data['Decrement 3.6-3.4V (s)'], 
        input_data['Max. Voltage Dischar. (V)'],
        input_data['Min. Voltage Charg. (V)'], 
        input_data['Time at 4.15V (s)']
    ]

    # Create grouped bar chart
    fig = go.Figure(data=[
        go.Bar(name='Feature Values', x=categories, y=values)
    ])

    # Update layout for grouped bars
    fig.update_layout(
        barmode='group',
        xaxis_title="Features",
        yaxis_title="Scaled Values",
        title="Battery Feature Comparison"
    )

    return fig

# --- Importing our model ---
def add_predictions(input_data):
    model = pickle.load(open("Model/knn_model.pkl", "rb"))
    scaler = pickle.load(open("Model/scaler.pkl", "rb"))
    # Converting our input data dictionary to an array
    input_array = np.array(list(input_data.values())).reshape(1, -1)
    input_array_scaled = scaler.transform(input_array)
    # Model predicting
    pred = model.predict(input_array_scaled)
    pred_value = int(pred[0])  # Ensure it's a clean integer

    # Define health status based on thresholds
    if pred_value > 750:
        status = "🟢 Healthy"
    elif pred_value > 300:
        status = "🟡 Warning"
    else:
        status = "🔴 Critical"

    # Styled prediction card
    st.markdown(f"""
    <style>
    .rul-card {{
        padding: 20px;
        text-align: center;
        margin-top: 20px;
        border: 2px solid #e5e7eb;
        border-radius: 12px;
        background-color: #ffffff;  /* Default white background */
        font-family: 'Segoe UI', sans-serif;
        box-shadow: 0 4px 10px rgba(0,0,0,0.1);
    }}
    .rul-card h3 {{
        color: #374151;
        margin-bottom: 10px;
        font-size: 26px;
        font-weight: 600;
    }}
    .rul-value {{
        font-size: 60px;   /* Bigger number */
        font-weight: 800;
        color: #2563eb;    /* Nice blue */
        margin: 10px 0;
    }}
    .rul-sub {{
        font-size: 18px;
        color: #6b7280;
        margin-top: -5px;
    }}
    </style>

    <div class="rul-card">
        <h3>Remaining Useful Life Prediction</h3>
        <div class="rul-value">{pred_value}</div>
        <div class="rul-sub">(in cycles)</div>
    </div>
""", unsafe_allow_html=True)

    # Header Title
    st.subheader(" Remaining Useful Life (RUL) Prediction")

    # Show status right below the value
    st.markdown(f"<div class='status'>{status}</div>", unsafe_allow_html=True)

    # Disclaimer
    st.write("⚠️ This app can assist in predicting battery life but should not be used as a substitute for expert evaluation.")

    # End styled container
    st.markdown("</div>", unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title = "RUL Predictor",
        page_icon = ":⏳:",
        layout = "wide",
        initial_sidebar_state = "expanded"
    )
    input_data = add_sidebar()

    # ---- Title & Description ----
    with st.container():
        st.title("Battery Remaining Useful Life Predictor")
        st.write(
            """
                This tool predicts the **Remaining Useful Life (RUL)** of batteries.  
                It uses the features provided to estimate how many cycles remain before failure.             """
            )
        
    with st.container():
        add_predictions(input_data)

        bar_chart = get_bar_chart(input_data)
        st.plotly_chart(bar_chart)

if __name__ == "__main__":

    main()
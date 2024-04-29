! pip install -r requirements.txt

import streamlit as st # type: ignore
import numpy as np
import pandas as pd
import xgboost as xgb # type: ignore

# Load the trained XGBoost model
model = xgb.Booster()
model.load_model('xgboost_model.model')

# Function to predict price based on user input
def predict_price(features):
    # Preprocess user input if necessary (like encoding categorical variables)
    # Convert features to DataFrame
    input_data = pd.DataFrame([features])
    # Use the trained model to predict the price
    dtest = xgb.DMatrix(input_data)
    predicted_price = model.predict(dtest)[0]
    return predicted_price

# Streamlit app
def main():
    st.title("Mobile Price Predictor")

    # User input section
    st.sidebar.header("Input Features")
    company_name = st.sidebar.text_input("Company Name")
    processor_name = st.sidebar.text_input("Processor Name")
    battery_size = st.sidebar.number_input("Battery Size")
    front_camera_number = st.sidebar.number_input("Front Camera Number")
    rear_camera_sum = st.sidebar.number_input("Rear Camera Sum")
    ram_size = st.sidebar.number_input("RAM Size")
    storage_size = st.sidebar.number_input("ROM/Storage Size")
    ratings = st.sidebar.number_input("Ratings")

    # Collect user inputs
    features = {
        'Company_Name': company_name,
        'Processor_Name': processor_name,
        'Battery_Size': battery_size,
        'Front_Camera_Number': front_camera_number,
        'Back/Rare_Camera_Sum': rear_camera_sum,
        'RAM_Size': ram_size,
        'ROM/Storage_Size': storage_size,
        'Ratings': ratings
    }

    # Predict price when user clicks the button
    if st.sidebar.button("Predict Price"):
        predicted_price = predict_price(features)
        st.success(f"Predicted Price: ₹{predicted_price:.2f}")

if __name__ == '__main__':
    main()

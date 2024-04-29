import streamlit as st
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load the trained XGBoost model
model = xgb.Booster()
model.load_model('xgboost_model.model')

def predict_price(features):
    # Preprocess user input
    input_data = pd.DataFrame([features])
    
    # Label encode categorical variables
    # Ensure that the categories match the ones used during training
    categories = {
        'Company_Name': ['POCO', 'realme', 'Realme', 'APPLE', 'Apple', 'SAMSUNG', 'OPPO', 'Google', 'vivo', 'Nothing',
                        'REDMI', 'Redmi', 'Mi', 'Xiaomi', '10A', '�9A', 'Nokia', 'MOTOROLA', 'A10E', 'Motorola',
                        'a', 'Moto', 'OnePlus', 'Huawei', 'Nexus', 'Alcatel', 'Lenovo', 'Infinix'],
        'Processor_Name': ['Mediatek', 'Helio', 'Qualcomm', 'MediaTek', 'Unisoc', '1', 'SC9863A', 'Octa-core', '12',
                          '12Months', 'Dimensity', 'Snapdragon', 'Brand', 'Ceramic', 'Water', 'iOS', 'nan', 'Exynos',
                          '0', 'SEC', 'NA', 'Octa', 'Samsung', 'MTK', 'SDM710', 'Google', 'Tensor', 'Turbo', 'Domestic',
                          'domestic', 'MT6762', 'Snapdragon@', '2.0', 'Mediateck', 'MSM8228', '2nd-gen', 'Qualcomm®',
                          'SC6531E', 'MT6260A', 'With', 'MTK6261D', 'Spreadtrum', 'N/A', 'MT6737M', 'Single', 'one',
                          'UNISOC', 'HiSilicon', 'HUAWEI', 'Kirin', 'MT6589', 'Cortex-A7', 'MTK6737', 'MSM8952', '18',
                          'MSM8909', 'MT6753', 'MTK8735', 'G37', 'Meditek', 'UniSoc']
    }
    label_encoders = {}
    for feature, cats in categories.items():
        label_encoders[feature] = LabelEncoder()
        label_encoders[feature].fit(cats)
        input_data[feature] = input_data[feature].apply(lambda x: x if x in cats else 'Others')  # Replace unknown categories with 'Others'
        input_data[feature] = label_encoders[feature].transform(input_data[feature])
    
    # Scale numeric features
    numeric_features = ['Battery_Size', 'Front_Camera_Number', 'Back/Rare_Camera_Sum', 'RAM_Size', 'ROM/Storage_Size', 'Ratings']
    scaler = StandardScaler()
    input_data[numeric_features] = scaler.fit_transform(input_data[numeric_features])
    
    # Ensure that the input data is in the correct format (numpy array)
    input_np = input_data.to_numpy()
    
    # Use the trained model to predict the price
    dtest = xgb.DMatrix(input_np)
    predicted_price = model.predict(dtest)[0]
    return predicted_price


# Streamlit app
def main():
    st.title("Mobile Price Predictor")

    # Default values for features
    default_values = {
        'Company_Name': 'POCO',
        'Processor_Name': 'Mediatek',
        'Battery_Size': 4000,
        'Front_Camera_Number': 16,
        'Back/Rare_Camera_Sum': 48,
        'RAM_Size': 6,
        'ROM/Storage_Size': 128,
        'Ratings': 4.5
    }

    # Animation
    st.sidebar.text("Mobile Features")

    # Image in sidebar
    st.sidebar.image("https://happycredit.in/cloudinary_opt/blog/best-phone-under-12000-72k21.webp", use_column_width=True)

    # User input section
    st.sidebar.header("Input Features")

    # List of unique company names including the provided names
    unique_company_names = ['POCO', 'realme', 'Realme', 'APPLE', 'Apple', 'SAMSUNG', 'OPPO', 'Google', 'vivo', 'Nothing',
                        'REDMI', 'Redmi', 'Mi', 'Xiaomi', '10A', '�9A', 'Nokia', 'MOTOROLA', 'A10E', 'Motorola',
                        'a', 'Moto', 'OnePlus', 'Huawei', 'Nexus', 'Alcatel', 'Lenovo', 'Infinix']

    company_name = st.sidebar.selectbox("Company Name", unique_company_names, index=unique_company_names.index(default_values['Company_Name']))

    # List of unique processor names including the provided names
    unique_processor_names = ['Mediatek', 'Helio', 'Qualcomm', 'MediaTek', 'Unisoc', '1', 'SC9863A', 'Octa-core', '12',
                          '12Months', 'Dimensity', 'Snapdragon', 'Brand', 'Ceramic', 'Water', 'iOS', 'nan', 'Exynos',
                          '0', 'SEC', 'NA', 'Octa', 'Samsung', 'MTK', 'SDM710', 'Google', 'Tensor', 'Turbo', 'Domestic',
                          'domestic', 'MT6762', 'Snapdragon@', '2.0', 'Mediateck', 'MSM8228', '2nd-gen', 'Qualcomm®',
                          'SC6531E', 'MT6260A', 'With', 'MTK6261D', 'Spreadtrum', 'N/A', 'MT6737M', 'Single', 'one',
                          'UNISOC', 'HiSilicon', 'HUAWEI', 'Kirin', 'MT6589', 'Cortex-A7', 'MTK6737', 'MSM8952', '18',
                          'MSM8909', 'MT6753', 'MTK8735', 'G37', 'Meditek', 'UniSoc']

    processor_name = st.sidebar.selectbox("Processor Name", unique_processor_names, index=unique_processor_names.index(default_values['Processor_Name']))

    battery_size = st.sidebar.number_input("Battery Size", value=default_values['Battery_Size'])
    front_camera_number = st.sidebar.number_input("Front Camera Number", value=default_values['Front_Camera_Number'])
    rear_camera_sum = st.sidebar.number_input("Rear Camera Sum", value=default_values['Back/Rare_Camera_Sum'])
    ram_size = st.sidebar.number_input("RAM Size", value=default_values['RAM_Size'])
    storage_size = st.sidebar.number_input("ROM/Storage Size", value=default_values['ROM/Storage_Size'])
    ratings = st.sidebar.number_input("Ratings", value=default_values['Ratings'])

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

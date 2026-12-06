
import streamlit as st
import pandas as pd
import joblib
import os

# Sets the page layout to centred mode and adds a title
st.set_page_config(page_title="SuperKart Sales Prediction Platform (Monolithic)", layout="centered")

# Cache the model so it only loads once when the app starts
@st.cache_resource
def load_prediction_model():
    # In your GitHub repo, make sure the .joblib file is in the same directory or adjust the path
    model_path = "forecast_superkart_sales_model.joblib"
    return joblib.load(model_path)

try:
    model = load_prediction_model()
    model_loaded = True
except Exception as e:
    st.error(f"⚠️ Could not load model file. Please ensure 'forecast_superkart_sales_model.joblib' is present in your app directory. Error: {e}")
    model_loaded = False

# Injects custom CSS to style
st.markdown("""
    <style>
    /* Main header styling */
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%);
        border-radius: 10px;
        margin-bottom: 0.5rem;
    }
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a1a;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        font-size: 2rem;
        font-weight: 700;
        color: #7c3aed;
        margin-bottom: 1rem;
    }
    .description {
        font-size: 1.1rem;
        color: #4a5568;
        max-width: 800px;
        margin: 0 auto;
        line-height: 1.6;
    }
    .stButton button {
        background-color: #7c3aed;
        color: white;
        font-weight: 600;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        border: none;
        font-size: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Main header
st.markdown("""
    <div class="main-header">
        <div class="main-title">Unlock Your Sales Potential 🚀</div>
        <div class="sub-title">SuperKart Predict! (Monolithic Mode)</div>
        <p class="description">
            This self-contained application loads the ML model directly into memory, rendering external API backends obsolete.
        </p>
    </div>
""", unsafe_allow_html=True)

st.divider()

# 2-column layout for input fields
col1, col2 = st.columns(2)

with col1:
    Product_Weight = st.number_input("Product Weight", min_value=0.0, value=12.66)
    Product_Sugar_Content = st.selectbox("Product Sugar Content", ["Low Sugar", "Regular", "No Sugar"])
    Product_Allocated_Area = st.number_input("Product Allocated Area", min_value=0.0, value=0.068)
    Product_MRP = st.number_input("Product MRP", min_value=0.0, value=116.7)
    Store_Size = st.selectbox("Store Size", ["Small", "Medium", "High"])

with col2:
    Store_Location_City_Type = st.selectbox("Store Location City Type", ["Tier 1", "Tier 2", "Tier 3"])
    Store_Type = st.selectbox("Store Type", ["Supermarket Type1", "Supermarket Type2", "Departmental Store", "Food Mart"])
    Store_Age_Years = st.number_input("Store Age (Years)", min_value=0, value=17)
    Product_Type_Category = st.selectbox("Product Type Category", ["Perishables", "Non Perishables"])
    Product_Id_char = st.selectbox("Product Id Char", ["FD", "NC", "DR"])

st.divider()

if st.button("⚡ Run Local Prediction", type="primary", use_container_width=True):
    if not model_loaded:
        st.error("Cannot execute prediction because the model failed to load.")
    elif Product_Weight == 0.0:
        st.warning("⚠️ Please enter a valid Product Weight")
    elif Product_MRP == 0.0:
        st.warning("⚠️ Please enter a valid Product MRP")
    else: 
        # Prepare identical DataFrame format expected by your scikit-learn/xgboost pipeline
        sample = {
            'Product_Weight': Product_Weight,
            'Product_Sugar_Content': Product_Sugar_Content,
            'Product_Allocated_Area': Product_Allocated_Area,
            'Product_MRP': Product_MRP,
            'Store_Size': Store_Size,
            'Store_Location_City_Type': Store_Location_City_Type,
            'Store_Type': Store_Type,
            'Store_Age_Years': Store_Age_Years,
            'Product_Type_Category': Product_Type_Category,
            'Product_Id_char': Product_Id_char
        }
        
        input_data = pd.DataFrame([sample])
        
        with st.spinner("Calculating predictions..."):
            try:
                # Predict locally
                predicted_sales = model.predict(input_data).tolist()[0]
                st.success("✅ Prediction Complete!")
                st.metric(label="Predicted Sales", value=f"£{predicted_sales:.2f}")
            except Exception as e:
                st.error(f"❌ Prediction execution failed: {str(e)}")

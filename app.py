import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import warnings

warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Car Selling Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 0.8rem;
        text-align: center;
        margin: 1rem 0;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("🚗 Car Selling Price Predictor")
st.markdown("*Predicting car selling prices using Decision Tree Regression | R² Score: 0.86*")

# ============ LOAD DATA AND MODEL ============
@st.cache_data
def load_data():
    """Load the dataset"""
    df = pd.read_csv('cardekho_data.csv')
    return df

@st.cache_resource
def load_model_and_encoders():
    """Load trained model, encoders, and metadata"""
    try:
        # Load model
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Load encoders
        with open('encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        
        # Load feature names
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        
        # Load metadata
        with open('model_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        return model, encoders, feature_names, metadata
    
    except FileNotFoundError as e:
        st.error(f"❌ Model files not found: {str(e)}")
        st.info("Please run `python train_model.py` first to train and save the model.")
        st.stop()

# Load data and model
df = load_data()
model, encoders, feature_names, metadata = load_model_and_encoders()

# ============ SIDEBAR - MODEL INFORMATION ============
with st.sidebar:
    
    
    st.header("📈 Dataset Info")
    st.metric("Total Records", len(df))
    st.metric("Training Samples", metadata['num_samples_train'])
    st.metric("Testing Samples", metadata['num_samples_test'])
    st.metric("Features", len(feature_names))
    
    st.divider()
    
    st.header("🔧 Best Hyperparameters")
    with st.expander("View Parameters"):
        for param, value in metadata['best_params'].items():
            st.write(f"**{param}:** `{value}`")
    
    st.divider()
    
    st.header("💡 How to Use")
    st.info("""
    1. **Adjust car features** using the input fields
    2. **Click 'Predict Price'** to get the estimate
    3. **Review metrics** for detailed analysis
    4. Explore **Data Explorer** tab for dataset insights
    """)

# ============ MAIN TABS ============
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Prediction", "📊 Data Explorer", "📈 Analysis", "ℹ️ About"])

# ============ TAB 1: PREDICTION ============
with tab1:
    st.header("Predict Car Selling Price")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("🚗 Basic Info")
        year = st.slider("Year of Manufacture", 2000, 2024, 2015)
        present_price = st.number_input("Present Price (in lakhs)", 0.5, 35.0, 5.0, step=0.5)
    
    with col2:
        st.subheader("⛽ Specifications")
        fuel_type = st.selectbox("Fuel Type", encoders['Fuel_Type'].classes_)
        transmission = st.selectbox("Transmission", encoders['Transmission'].classes_)
    
    with col3:
        st.subheader("📍 Additional")
        kms_driven = st.number_input("Kilometers Driven", 0, 500000, 50000, step=5000)
        seller_type = st.selectbox("Seller Type", encoders['Seller_Type'].classes_)
        owner = st.slider("Previous Owners", 0, 3, 0)
    
    # Prediction button
    if st.button("🔮 Predict Price", use_container_width=True, key="predict_btn"):
        try:
            # Prepare input data
            input_data = pd.DataFrame({
                'Year': [year],
                'Present_Price': [present_price],
                'Kms_Driven': [kms_driven],
                'Fuel_Type': [fuel_type],
                'Seller_Type': [seller_type],
                'Transmission': [transmission],
                'Owner': [owner]
            })
            
            # Encode categorical variables
            X_pred = input_data.copy()
            for col in X_pred.columns:
                if col in encoders:
                    X_pred[col] = encoders[col].transform(X_pred[col])
            
            # Make prediction
            prediction = model.predict(X_pred)[0]
            
            # Display prediction result
            st.markdown(f"""
            <div class="prediction-box">
                <h2>Estimated Selling Price</h2>
                <h1>₹ {prediction:.2f} Lakhs</h1>
                <p>Model Confidence (R² Score): <b>{metadata['test_r2']:.2%}</b></p>
            </div>
            """, unsafe_allow_html=True)
            
            # Detailed metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Present Price", f"₹ {present_price:.2f}L")
            
            with col2:
                depreciation = present_price - prediction
                depreciation_pct = (depreciation / present_price) * 100
                st.metric("Depreciation", f"₹ {depreciation:.2f}L ({depreciation_pct:.1f}%)")
            
            with col3:
                retention = (prediction / present_price) * 100
                st.metric("Retention %", f"{retention:.1f}%")
            
            with col4:
                age = 2024 - year
                st.metric("Car Age", f"{age} years")
            
            # Additional insights
            st.divider()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📋 Input Summary")
                summary_df = pd.DataFrame({
                    'Feature': ['Year', 'Present Price', 'KMs Driven', 'Fuel Type', 'Seller Type', 'Transmission', 'Owner'],
                    'Value': [year, f"{present_price:.2f}L", f"{kms_driven:,}", fuel_type, seller_type, transmission, owner]
                })
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
            
            with col2:
                st.subheader("💰 Price Analysis")
                price_change = prediction - present_price
                price_change_pct = (price_change / present_price) * 100
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Price Change", f"₹ {price_change:.2f}L", f"{price_change_pct:.1f}%")
                with col_b:
                    expected_value = present_price * 0.75  # Expected ~75% retention
                    comparison = prediction - expected_value
                    st.metric("vs. Expected", f"₹ {comparison:.2f}L", "Above avg" if comparison > 0 else "Below avg")
        
        except Exception as e:
            st.error(f"❌ Error in prediction: {str(e)}")

# ============ TAB 2: DATA EXPLORER ============
with tab2:
    st.header("📊 Dataset Explorer")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dataset Overview")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.subheader("Statistical Summary")
        st.dataframe(df.describe().round(2), use_container_width=True)
    
    with col2:
        st.subheader("Data Quality")
        quality_metrics = {
            'Total Records': len(df),
            'Missing Values': df.isnull().sum().sum(),
            'Duplicates': df.duplicated().sum(),
            'Features': df.shape[1]
        }
        
        for metric, value in quality_metrics.items():
            if value == 0:
                st.success(f"✓ {metric}: {value}")
            else:
                st.info(f"ℹ {metric}: {value}")
        
        st.subheader("Categorical Features")
        for col in df.select_dtypes(include='object').columns:
            if col != 'Car_Name':
                st.write(f"**{col}** ({df[col].nunique()} unique)")
                st.write(df[col].value_counts().to_dict())

# ============ TAB 3: ANALYSIS ============
with tab3:
    st.header("📈 Model Analysis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Model Performance")
        st.metric("Training R²", f"{metadata['train_r2']:.4f}")
        st.metric("Testing R²", f"{metadata['test_r2']:.4f}")
        st.metric("Baseline R²", f"{metadata['baseline_r2']:.4f}")
    
    with col2:
        st.subheader("Model Quality")
        overfitting = abs(metadata['train_r2'] - metadata['test_r2'])
        st.metric("Overfitting Gap", f"{overfitting:.4f}")
        
        if overfitting < 0.05:
            st.success("✓ Excellent generalization")
        elif overfitting < 0.1:
            st.info("✓ Good generalization")
        else:
            st.warning("⚠ Possible overfitting")
    
    with col3:
        st.subheader("Improvement")
        improvement = metadata['test_r2'] - metadata['baseline_r2']
        improvement_pct = (improvement / metadata['baseline_r2']) * 100
        st.metric("Score Improvement", f"{improvement:.4f}")
        st.metric("% Improvement", f"{improvement_pct:.1f}%")
    
    st.divider()
    
    st.subheader("Feature Importance Info")
    st.info("""
    **Features Used:**
    - Year (Manufacturing year)
    - Present_Price (Current market value)
    - Kms_Driven (Total distance)
    - Fuel_Type (Petrol, Diesel, CNG)
    - Seller_Type (Dealer, Individual)
    - Transmission (Manual, Automatic)
    - Owner (Number of previous owners)
    """)

# ============ TAB 4: ABOUT ============
with tab4:
    st.header("ℹ️ About This Application")
    
    st.markdown("""
    ### 🎯 Overview
    This application predicts **car selling prices** using a **Decision Tree Regression** model 
    trained on the CarEkho dataset (Indian used car marketplace data).
    
    ### 📊 Model Specifications
    - **Algorithm:** Decision Tree Regressor
    - **Training Approach:** RandomizedSearchCV for hyperparameter tuning
    - **Data:** 301 car records (after removing duplicates)
    - **Train/Test Split:** 80/20
    - **Performance:** 86% accuracy (R² Score)
    
    ### 🔧 Model Pipeline
    1. **Data Loading** - Load from cardekho_data.csv
    2. **Data Cleaning** - Remove duplicates, handle missing values
    3. **Feature Engineering** - Drop Car_Name, encode categorical variables
    4. **Preprocessing** - Label encoding for categorical features
    5. **Hyperparameter Tuning** - RandomizedSearchCV (100 iterations, 5-fold CV)
    6. **Model Training** - Train final model with best parameters
    7. **Serialization** - Save model and encoders to pickle files
    
    ### 📈 Performance Metrics
    """)
    
    metric_cols = st.columns(4)
    with metric_cols[0]:
        st.metric("Test R²", f"{metadata['test_r2']:.4f}")
    with metric_cols[1]:
        st.metric("Train R²", f"{metadata['train_r2']:.4f}")
    with metric_cols[2]:
        st.metric("Baseline R²", f"{metadata['baseline_r2']:.4f}")
    with metric_cols[3]:
        st.metric("Improvement", f"{(metadata['test_r2'] - metadata['baseline_r2']):.4f}")
    
    st.markdown("""
    ### 💡 How Predictions Work
    1. You provide car specifications (year, price, mileage, etc.)
    2. Categorical features are encoded using trained LabelEncoders
    3. The trained Decision Tree model makes a prediction
    4. Selling price is estimated based on learned patterns
    
    ### 📁 Model Files
    - `model.pkl` - Trained Decision Tree model
    - `encoders.pkl` - Label encoders for categorical features
    - `feature_names.pkl` - Feature names in correct order
    - `model_metadata.pkl` - Model performance metrics and parameters
    
    ### 🎓 Technology Stack
    - **Framework:** Streamlit (Web UI)
    - **ML Library:** scikit-learn
    - **Data Processing:** pandas, numpy
    - **Serialization:** pickle
    
    ### 📊 Dataset Features
    - **Target:** Selling_Price (in lakhs)
    - **Features:** Year, Present_Price, Kms_Driven, Fuel_Type, Seller_Type, Transmission, Owner
    - **Records:** 301 cars
    - **Data Quality:** No missing values
    
    ### ✨ Key Features
    - ✓ Real-time predictions
    - ✓ Multiple metric visualizations
    - ✓ Data explorer with statistics
    - ✓ Model performance analysis
    - ✓ Pickle-based model persistence
    - ✓ Clean, intuitive UI
    
    ### 📚 References
    - Original Notebook: `Selling_Price_Predictor.ipynb`
    - Training Script: `train_model.py`
    - Dataset: `cardekho_data.csv`
    """)
    
    st.divider()
    st.markdown("<p style='text-align: center; color: gray;'>Built with ❤️ using Streamlit | Decision Tree Regression Model | R² Score: 0.86</p>", unsafe_allow_html=True)

import streamlit as st
import joblib
import numpy as np

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load('model.jb')

model = load_model()

# App title and description
st.title("Credit Card Fraud Detection")
st.write("Enter the transaction details below to predict if it's fraudulent.")

# Create input fields for all features
# Features: Time, V1-V28, Amount (total 30 features, excluding Class)
feature_names = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9',
                 'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19',
                 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount']

# Use columns for better layout
col1, col2, col3 = st.columns(3)

input_data = {}
for i, feature in enumerate(feature_names):
    if i % 3 == 0:
        with col1:
            input_data[feature] = st.number_input(f"{feature}", value=0.0, step=0.01)
    elif i % 3 == 1:
        with col2:
            input_data[feature] = st.number_input(f"{feature}", value=0.0, step=0.01)
    else:
        with col3:
            input_data[feature] = st.number_input(f"{feature}", value=0.0, step=0.01)

# Predict button
if st.button("Predict Fraud"):
    # Prepare input as numpy array
    input_array = np.array([input_data[feature] for feature in feature_names]).reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0]
    
    # Display results
    st.subheader("Prediction Results")
    if prediction == 1:
        st.error("🚨 **FRAUD DETECTED!** This transaction is likely fraudulent.")
    else:
        st.success("✅ **LEGITIMATE TRANSACTION.** This transaction appears safe.")
    
    st.write(f"**Fraud Probability:** {probability[1]:.2%}")
    st.write(f"**Legitimate Probability:** {probability[0]:.2%}")

# Sidebar with info
with st.sidebar:
    st.header("About the Model")
    st.write("This app uses a Logistic Regression model trained on the Credit Card Fraud dataset.")
    st.write("- Trained on balanced data (492 fraud + 492 legitimate samples).")
    st.write("- Test Accuracy: ~95.9%")
    st.write("- Features are PCA-transformed (V1-V28) for anonymity.")
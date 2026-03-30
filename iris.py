import streamlit as st
import pickle
import numpy as np

# Load model with error handling
try:
    model = pickle.load(open("model.pkl", "rb"))
except FileNotFoundError:
    st.error("Model file 'model.pkl' not found! Please ensure it's in the same directory.")

st.title("🌸 Iris Regression App")
st.write("Predicting Petal Length based on other dimensions.")

# Input fields
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, value=5.0)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, value=3.0)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, value=1.0)

if st.button("Predict"):
    # Create the feature array
    features = np.array([[sepal_length, sepal_width, petal_width]])
    
    try:
        prediction = model.predict(features)
        
        # If prediction is a 2D array/list, we take the first element
        result = prediction[0]
        
        st.success(f"Predicted Petal Length: {result:.2f} cm")
        st.balloons()
    except ValueError as e:
        st.error(f"Error: {e}")
        st.info("Tip: This usually happens if the model expects 4 features but got 3.")
import streamlit as st
import joblib
import pandas as pd

st.title('Heart Disease Risk Prediction (Demo)')
st.write('Provide patient data and press Predict.')

MODEL_PATH = '../models/RandomForest.pkl'
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f'Could not load model: {e}')
    st.stop()

# Example inputs (adjust as per dataset)
age = st.number_input('age', min_value=1, max_value=120, value=55)
sex = st.selectbox('sex', [0,1])
cp = st.number_input('cp', min_value=0, max_value=3, value=1)
trestbps = st.number_input('trestbps', value=130)
chol = st.number_input('chol', value=250)
fbs = st.selectbox('fbs', [0,1])
restecg = st.number_input('restecg', min_value=0, max_value=2, value=1)
thalach = st.number_input('thalach', value=150)
exang = st.selectbox('exang', [0,1])
oldpeak = st.number_input('oldpeak', value=1.0, step=0.1)
slope = st.number_input('slope', min_value=0, max_value=2, value=1)
ca = st.number_input('ca', min_value=0, max_value=3, value=0)
thal = st.number_input('thal', min_value=0, max_value=3, value=2)

input_df = pd.DataFrame([
    {'age':age,'sex':sex,'cp':cp,'trestbps':trestbps,'chol':chol,'fbs':fbs,'restecg':restecg,
     'thalach':thalach,'exang':exang,'oldpeak':oldpeak,'slope':slope,'ca':ca,'thal':thal}
])

if st.button('Predict'):
    proba = model.predict_proba(input_df)[:,1][0]
    pred = int(proba > 0.5)
    st.success(f'Prediction: {pred} (prob={proba:.2f})')

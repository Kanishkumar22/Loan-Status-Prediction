import streamlit as st
import numpy as np
import pandas as pd
import pickle


from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "Models" / "loan_status_pred_lr_21Dec.pkl"

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)
    
st.title('Loan Status Prediction Web App')
st.write('Fill the details below to generate the predection')


col1,col2 = st.columns(2)

with col1:
    gender = st.selectbox('Gender',['Male','Female'])
    married = st.selectbox('Married',['Yes','No'])
    dependents = st.slider('Dependents',0,4)
    education = st.selectbox('Education',['Graduate','Not Graduate'])
    self_emp = st.selectbox('Self Employed',['Yes','No'])

with col2:
    app_income = st.number_input('Applicant Income',1025.0,32540.0,15000.0) # min=10225, max=32540, default = 15000
    co_app_income = st.number_input('Co-Applicant Income',0.0,8895.0,3450.0)
    loanamount = st.number_input('Loan Amount',30.0,495.0,245.0)
    loan_amt_term = st.selectbox('Loan Amount Term',[84.0,120.0,180.0,240.0,300.0,360.0,480.0])
    credit_hist = st.slider('Credit History',0,1)
    property_area = st.selectbox('Property Area',['Rural','Urban','Semi-Urban'])

gender = 1 if gender == "Male" else 0
married = 1 if married == "Yes" else 0
education = 1 if education == "Graduate" else 0
self_emp = 1 if self_emp == "Yes" else 0

if property_area == "Urban":
    pa_urb, pa_rur, pa_su = 1,0,0
elif property_area == "Semi-Urban":
    pa_urb, pa_rur, pa_su = 0,0,1
else:
    pa_urb, pa_rur, pa_su = 0,1,0


test_data = [gender, married, dependents, education, self_emp,app_income,
              co_app_income, loanamount,loan_amt_term, credit_hist, pa_su,pa_urb]

test_data = np.array(test_data).reshape(1,12)

cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
       'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
       'Loan_Amount_Term', 'Credit_History', 'Property_Area_Semiurban',
       'Property_Area_Urban']

test_df = pd.DataFrame(test_data,columns=cols)

st.write(test_df)

if st.button('Predict Loan Status'):
    pred = model.predict(test_df)
    st.success(f'Prediction {pred}')

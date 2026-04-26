import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_PATH = 'telecom_churn_data.csv'
MODEL_PATH = 'rf_model.pkl'
TARGET_COL = 'Churn'


@st.cache_resource
def load_model():
	return pickle.load(open(MODEL_PATH, 'rb'))


@st.cache_data
def load_data():
	df = pd.read_csv(DATA_PATH)
	df = df.ffill()
	df.drop_duplicates(inplace=True)

	num_cols = df.select_dtypes(include=np.number).columns
	for col in num_cols:
		q1 = df[col].quantile(0.25)
		q3 = df[col].quantile(0.75)
		iqr = q3 - q1
		df = df[(df[col] >= q1 - 1.5 * iqr) & (df[col] <= q3 + 1.5 * iqr)]

	return df


@st.cache_data
def build_preprocessing(df):
	num_cols = df.select_dtypes(include=np.number).columns.tolist()
	cat_cols = df.select_dtypes(include='object').columns.tolist()

	encoders = {}
	df_encoded = df.copy()
	for col in cat_cols:
		le = LabelEncoder()
		df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
		encoders[col] = le

	if TARGET_COL not in df_encoded.columns:
		raise ValueError(f"Target column '{TARGET_COL}' not found.")

	feature_cols = [c for c in df_encoded.columns if c != TARGET_COL]
	x = df_encoded[feature_cols]

	scaler = StandardScaler()
	scaler.fit(x)

	return feature_cols, num_cols, cat_cols, encoders, scaler


st.set_page_config(page_title='Customer Churn Prediction', layout='centered')
st.title('Customer Churn Prediction')

if not os.path.exists(DATA_PATH):
	st.error(f"Missing dataset: '{DATA_PATH}'. Place it next to app.py and refresh.")
	st.stop()

if not os.path.exists(MODEL_PATH):
	st.error(f"Missing model: '{MODEL_PATH}'. Place it next to app.py and refresh.")
	st.stop()

df = load_data()
feature_cols, num_cols, cat_cols, encoders, scaler = build_preprocessing(df)
model = load_model()

input_data = {}
invalid_inputs = []

st.subheader('Input Features')
for col in feature_cols:
	if col in cat_cols:
		options = sorted(df[col].dropna().astype(str).unique().tolist())
		input_data[col] = st.selectbox(col, options)
	else:
		min_val = float(df[col].min())
		max_val = float(df[col].max())
		default_val = float(df[col].median())
		input_data[col] = st.number_input(col, min_value=min_val, max_value=max_val, value=default_val)

if invalid_inputs:
	st.error('Some inputs are not in the training data vocabulary. Please choose known values.')
	st.stop()

if st.button('Predict'):
	input_df = pd.DataFrame([input_data])

	for col, le in encoders.items():
		if col in input_df.columns:
			input_df[col] = le.transform(input_df[col].astype(str))

	input_scaled = scaler.transform(input_df[feature_cols])
	prediction = model.predict(input_scaled)[0]

	if prediction == 1:
		st.error('Churn Risk: High')
	else:
		st.success('Churn Risk: Low')

	if hasattr(model, 'predict_proba'):
		prob = model.predict_proba(input_scaled)[0][1]
		st.caption(f'Churn probability: {prob:.2%}')

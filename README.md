# Project-1
Customer champ
# =========================================================
# Customer Churn Chatbot - Full code (Customized Version)
# Paste this entire block into one Google Colab cell and run
# =========================================================

# 0) Install required libraries
!pip install -q gradio pandas scikit-learn matplotlib seaborn

# 1) Imports
import os, re, urllib.request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import gradio as gr

# 2) Download dataset using the simple 'wget' method
# This is more reliable in Google Colab.
print("Downloading dataset...")
!wget -q "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
csv_name = "Telco-Customer-Churn.csv"
print("Downloaded dataset ->", csv_name)

# 3) Load the data
df = pd.read_csv(csv_name)
print("Raw rows:", len(df))
# display(df.head()) # You can uncomment this to see the data table

# 4) Quick cleaning + conversions
# drop customerID (not a feature)
if 'customerID' in df.columns:
    df = df.drop(columns=['customerID'])

# TotalCharges sometimes is blank -> convert to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Fill missing TotalCharges with MonthlyCharges * tenure (simple heuristic)
if df['TotalCharges'].isnull().sum() > 0:
    df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'] * df['tenure'])

# Convert target to binary
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 5) Basic EDA prints (small)
print("\n--- Data Info ---")
print("Columns:", list(df.columns))
print("Churn distribution:\n", df['Churn'].value_counts(normalize=True))

# 6) Preprocessing: convert categorical columns to dummies
# Keep numeric columns
numeric_cols = ['tenure','MonthlyCharges','TotalCharges','SeniorCitizen']
# Convert SeniorCitizen to numeric if object
df['SeniorCitizen'] = df['SeniorCitizen'].astype(int)

# List object (categorical) columns
cat_cols = df.select_dtypes(include=['object']).columns.tolist()
print("Categorical columns:", cat_cols)

# Create dummies
df_processed = pd.get_dummies(df, drop_first=True)

# Separate X and y
X = df_processed.drop('Churn', axis=1)
y = df_processed['Churn']

# Save feature columns for later alignment
feature_cols = X.columns.tolist()

# 7) Scale numeric columns
scaler = StandardScaler()
# Find which of numeric_cols are actually in X (after get_dummies numeric ones remain)
num_cols_in_X = [c for c in numeric_cols if c in X.columns]
X[num_cols_in_X] = scaler.fit_transform(X[num_cols_in_X])

# 8) Train/Test split & model
print("\n--- Training Model ---")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
print("Model training complete.")

# 9) Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n--- Model Performance ---")
print(f"Test Accuracy: {acc*100:.2f}%")
print("Classification report:")
print(classification_report(y_test, y_pred))

# 10) Helper: function to take a dict of raw features, preprocess and predict probability
def preprocess_single_row(raw):
    """
    raw: dict with raw keys (like 'tenure', 'MonthlyCharges', 'Contract', etc.)
    returns: X_row aligned to training features (pd.DataFrame with single row)
    """
    # start from DataFrame
    row = pd.DataFrame([raw])
    # Ensure necessary numeric columns exist
    if 'tenure' not in row.columns:
        row['tenure'] = 12
    if 'MonthlyCharges' not in row.columns:
        row['MonthlyCharges'] = 70.0
    if 'TotalCharges' not in row.columns or pd.isna(row.loc[0,'TotalCharges']):
        row['TotalCharges'] = float(row['MonthlyCharges']) * float(row['tenure'])
    # SeniorCitizen fallback
    if 'SeniorCitizen' not in row.columns:
        row['SeniorCitizen'] = 0
    # Convert dtypes
    row['SeniorCitizen'] = row['SeniorCitizen'].astype(int)
    # One-hot encode like training
    row_enc = pd.get_dummies(row, drop_first=True)
    # Align columns
    for col in feature_cols:
        if col not in row_enc.columns:
            row_enc[col] = 0
    row_enc = row_enc[feature_cols]  # order exactly like training
    # Scale numeric
    for c in num_cols_in_X:
        row_enc[c] = scaler.transform(row_enc[[c]])
    return row_enc

def predict_from_raw(raw):
    """
    raw: dict (human-friendly keys)
    returns: (prob_churn, pred_label)
    """
    Xr = preprocess_single_row(raw)
    prob = model.predict_proba(Xr)[0][1]  # probability of class 1 -> churn
    pred = model.predict(Xr)[0]
    return prob, pred

# 11) Simple heuristic parser: parse plain chat text into features
def parse_text_to_features(text):
    """
    Try to extract common features from plain english/tamil-like text.
    If a value not found, we use safe default.
    """
    t = text.lower()
    # defaults
    out = {
        'tenure': 12,
        'MonthlyCharges': 70.0,
        'TotalCharges': None,
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'TechSupport': 'No',
        'MultipleLines': 'No',
        'gender': 'Male'
    }
    # numbers for tenure
    m = re.search(r'(\d+)\s*(months|month|tenure)', t)
    if m:
        out['tenure'] = int(m.group(1))
    else:
        m2 = re.search(r'tenure[:=]?\s*(\d+)', t)
        if m2:
            out['tenure'] = int(m2.group(1))
    # monthly charges
    m = re.search(r'monthly\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)', t)
    if m:
        out['MonthlyCharges'] = float(m.group(1))
    else:
        m2 = re.search(r'([0-9]+)\s*(rs|rupees|₹|\$)\s*per', t)
        if m2:
            out['MonthlyCharges'] = float(m2.group(1))
    # contract keywords
    if 'one year' in t or '1 year' in t or 'one-year' in t:
        out['Contract'] = 'One year'
    if 'two year' in t or '2 year' in t or 'two-year' in t:
        out['Contract'] = 'Two year'
    if 'month-to-month' in t or 'month to month' in t:
        out['Contract'] = 'Month-to-month'
    # internet
    if 'fiber' in t:
        out['InternetService'] = 'Fiber optic'
    if 'dsl' in t:
        out['InternetService'] = 'DSL'
    if 'no internet' in t or 'no internet service' in t:
        out['InternetService'] = 'No'
    # online security / techsupport
    if 'no online security' in t or 'online security no' in t or 'no security' in t:
        out['OnlineSecurity'] = 'No'
    if 'has online security' in t or 'online security yes' in t or 'secure' in t:
        out['OnlineSecurity'] = 'Yes'
    if 'tech support yes' in t or 'has tech support' in t or 'support yes' in t:
        out['TechSupport'] = 'Yes'
    if 'no tech' in t or 'no tech support' in t:
        out['TechSupport'] = 'No'
    # payment method
    if 'electronic' in t or 'electronic check' in t:
        out['PaymentMethod'] = 'Electronic check'
    if 'bank' in t and 'transfer' in t:
        out['PaymentMethod'] = 'Bank transfer (automatic)'
    if 'credit card' in t:
        out['PaymentMethod'] = 'Credit card (automatic)'
    if 'mailed' in t or 'mailed check' in t:
        out['PaymentMethod'] = 'Mailed check'
    # senior citizen
    if 'senior' in t or 'old' in t:
        out['SeniorCitizen'] = 1
    # partner / dependents
    if 'partner yes' in t or 'has partner' in t or 'with partner' in t:
        out['Partner'] = 'Yes'
    if 'dependents yes' in t or 'has dependents' in t:
        out['Dependents'] = 'Yes'
    # paperless
    if 'paperless no' in t or 'not paperless' in t:
        out['PaperlessBilling'] = 'No'
    # MultipleLines
    if 'multiple lines yes' in t or 'multiple lines' in t:
        out['MultipleLines'] = 'Yes'
    return out

# 12) Reason generator (simple human explanation)
training_means = df[['tenure','MonthlyCharges']].mean()

def generate_reasons(raw, prob):
    reasons = []
    if raw['tenure'] < training_means['tenure']:
        reasons.append("Short tenure — customer is new/young (higher churn risk).")
    if raw['MonthlyCharges'] > training_means['MonthlyCharges']:
        reasons.append("High monthly charge compared to average.")
    if raw.get('Contract','Month-to-month').lower().startswith('month'):
        reasons.append("Month-to-month contract (no long-term commitment).")
    if raw.get('InternetService','Fiber optic').lower().startswith('fiber') and raw.get('OnlineSecurity','No') == 'No':
        reasons.append("Fiber user without Online Security — may be unhappy with service.")
    if raw.get('TechSupport','No') == 'No' and raw.get('InternetService','No') != 'No':
        reasons.append("No Tech Support — lack of support increases churn.")
    if raw.get('PaymentMethod','Electronic check') == 'Electronic check':
        reasons.append("Pays with Electronic Check (historically higher churn).")
    if not reasons:
        reasons.append("No clear quick reason — model decision based on combination of features.")
    # final sentiment
    if prob > 0.7:
        sentiment = "High chance of churn 🚨"
    elif prob > 0.45:
        sentiment = "Medium chance of churn ⚠️"
    else:
        sentiment = "Low chance of churn ✅"
    return sentiment, reasons

# 13) Chat function to connect with Gradio
def chat_predict(text):
    """
    Input: free-text (like: 'tenure 3 months, monthly 90, month-to-month, no online security')
    Output: friendly reply with probability and reasons
    """
    raw = parse_text_to_features(text)
    prob, pred = predict_from_raw(raw)
    sentiment, reasons = generate_reasons(raw, prob)
    prob_pct = f"{prob*100:.1f}%"
    label = "Will churn" if pred==1 else "Likely stay"
    # Build reply in friendly style
    reply = f"Prediction: {prob_pct} chance of churn.\nQuick verdict: {label} — {sentiment}\n\nKey Factors:\n"
    for i,r in enumerate(reasons,1):
        reply += f"• {r}\n"
    return reply

# 14) Launch Gradio UI
print("\n--- Launching Chatbot Interface ---")
print("A public URL will appear below. Click it to open the chatbot.")
iface = gr.Interface(
    fn=chat_predict,
    inputs=gr.Textbox(lines=5, placeholder="Type customer info: e.g. 'tenure 3 months, monthly 90, month-to-month, no online security'"),
    outputs=gr.Textbox(label="AI Prediction"),
    title="Customer Churn Predictor Chatbot 🤖",
    description="Type simple info about a customer in plain text. The AI will predict the churn probability and give simple reasons."
)

# run (share=True gives a public link, good for demo)
iface.launch(share=True, debug=True)


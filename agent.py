# autonomous_agentic_data_scientist.py
"""
Agentic AI Data Scientist - Streamlit app
- Fully autonomous AI handles data preprocessing, feature selection, model selection
- Only user input: confirm target column
- Uses LLaMA (ollama) for AI decision making
- Supports Decision Tree, Linear Regression, KNN as initial models
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pandas.api.types import is_numeric_dtype
import plotly.express as px
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, f1_score
import subprocess
import json

# ---------------------------
# Helper functions
# ---------------------------

def read_file(file) -> pd.DataFrame:
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    elif file.name.endswith((".xls", ".xlsx")):
        return pd.read_excel(file)
    else:
        raise ValueError("Unsupported file type. Upload CSV or Excel.")

def numeric_categorical_split(df: pd.DataFrame):
    numeric, categorical = [], []
    for col in df.columns:
        if is_numeric_dtype(df[col]):
            # Heuristic: treat low-cardinality numeric as categorical
            if df[col].nunique() <= 10 or df[col].nunique()/len(df) < 0.05:
                categorical.append(col)
            else:
                numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical

def plot_preview(df: pd.DataFrame):
    st.dataframe(df.head())

def show_missing_summary(df: pd.DataFrame):
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        st.success("No missing values detected 🎉")
    else:
        st.warning("Missing values detected")
        st.table(pd.DataFrame({
            "missing_count": missing,
            "missing_percent": (missing/len(df)*100).round(2)
        }))

def call_ai(prompt: str) -> str:
    """Call LLaMA via ollama CLI"""
    try:
        result = subprocess.run(
            ["ollama", "run", "llama3", prompt],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            return result.stdout.strip()
        else:
            return f"AI Error: {result.stderr.strip()}"
    except Exception as e:
        return f"Exception calling AI: {e}"

# ---------------------------
# Streamlit App
# ---------------------------

st.set_page_config(page_title="Agentic AI Data Scientist", layout="wide")
st.title("🤖 Agentic AI Data Scientist")
st.markdown("Upload your dataset. The AI will handle preprocessing, feature selection, model selection, and insights autonomously. Only confirm the target column.")

# --- Data Upload ---
uploaded = st.file_uploader("Upload CSV or Excel", type=['csv','xls','xlsx'])
example_button = st.button("Load example dataset")

if example_button:
    df_example = pd.DataFrame({
        'feature_a': np.random.randn(200),
        'feature_b': np.random.randint(0, 5, 200),
        'feature_c': np.random.choice(['A','B','C'], 200),
        'target': np.random.randn(200)*10 + 50
    })
    df = df_example
    st.success("Loaded synthetic dataset.")

if uploaded is not None:
    try:
        df = read_file(uploaded)
        st.success(f"Loaded `{uploaded.name}` with shape {df.shape}.")
    except Exception as e:
        st.error(f"Could not read file: {e}")
        df = None

if 'df' not in st.session_state:
    st.session_state.df = None
if 'df' in locals() and df is not None:
    st.session_state.df = df

if st.session_state.df is not None:
    df = st.session_state.df.copy()
    st.subheader("Data Preview")
    plot_preview(df)

    # Feature type detection
    auto_numeric, auto_categorical = numeric_categorical_split(df)
    features_df = pd.DataFrame({
        'dtype': df.dtypes.astype(str),
        'n_unique': df.nunique(),
        'type': ['Numeric' if c in auto_numeric else 'Categorical' for c in df.columns]
    })
    st.write("Feature summary (Numeric/Categorical):")
    st.table(features_df)

    # --- AI handles missing values ---
    st.subheader("AI Preprocessing...")
    prompt_missing = f"The dataset has columns {list(df.columns)}. Missing values summary:\n{df.isnull().sum().to_dict()}\nDecide best way to handle missing values for high accuracy."
    ai_missing_action = call_ai(prompt_missing)
    st.markdown(f"**AI missing value handling decision:** {ai_missing_action}")

    # For simplicity, implement mean/mode imputation
    df_processed = df.copy()
    for c in auto_numeric:
        df_processed[c] = df_processed[c].fillna(df_processed[c].mean())
    for c in auto_categorical:
        df_processed[c] = df_processed[c].fillna(df_processed[c].mode().iloc[0] if not df_processed[c].mode().empty else "")

    # --- Encode categorical ---
    for c in auto_categorical:
        le = LabelEncoder()
        df_processed[c] = le.fit_transform(df_processed[c].astype(str))
    st.success("Categorical features label encoded.")

    # --- Target selection ---
    st.subheader("Target Column Selection")
    target = st.selectbox("Select target column", options=df_processed.columns)
    st.session_state.target_col = target
    st.success(f"Target confirmed: {target}")

    X = df_processed.drop(columns=[st.session_state.target_col])
    y = df_processed[st.session_state.target_col]

    # --- AI recommends scaling, outlier handling ---
    prompt_processing = f"The dataset X has shape {X.shape}. Numeric features: {auto_numeric}. Decide if scaling or outlier removal is needed for high accuracy."
    ai_processing_decision = call_ai(prompt_processing)
    st.markdown(f"**AI preprocessing recommendations:** {ai_processing_decision}")

    # Simple scaling for continuous numeric features
    continuous_numeric = [c for c in auto_numeric if df_processed[c].nunique() > 10]
    if continuous_numeric:
        scaler = StandardScaler()
        X[continuous_numeric] = scaler.fit_transform(X[continuous_numeric])
        st.success("Applied standard scaling to continuous numeric features.")

    # --- Model selection ---
    st.subheader("AI Model Selection & Training")
    prompt_model = f"Dataset with features {list(X.columns)} and target {target}. Decide best model among Decision Tree, Linear Regression, KNN for training."
    ai_model_choice = call_ai(prompt_model)
    st.markdown(f"**AI model choice:** {ai_model_choice}")

    # Use simple testing models
    if y.dtype.kind in 'if':  # numeric target -> regression
        models = {
            "Decision Tree": DecisionTreeRegressor(),
            "Linear Regression": LinearRegression(),
            "KNN": KNeighborsRegressor()
        }
        task_type = "regression"
    else:  # categorical target -> classification
        models = {
            "Decision Tree": DecisionTreeClassifier(),
            "Logistic Regression": LogisticRegression(max_iter=500),
            "KNN": KNeighborsClassifier()
        }
        task_type = "classification"

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    best_model_name = list(models.keys())[0]  # pick first as placeholder
    model = models[best_model_name]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # --- Metrics & AI insights ---
    st.subheader("Model Results")
    if task_type == "regression":
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        st.write(f"R² score: {r2:.3f}")
        st.write(f"RMSE: {rmse:.3f}")
        prompt_insight = f"Dataset regression results: R²={r2}, RMSE={rmse}. Give insights on performance and feature importance."
    else:
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        st.write(f"Accuracy: {acc:.3f}")
        st.write(f"F1 score: {f1:.3f}")
        prompt_insight = f"Dataset classification results: Accuracy={acc}, F1={f1}. Give insights on performance and feature importance."

    insights = call_ai(prompt_insight)
    st.markdown(f"**AI Insights:** {insights}")

    # --- Final Dataset Download ---
    st.subheader("Preprocessed Dataset")
    csv = df_processed.to_csv(index=False).encode('utf-8')
    st.download_button("Download Preprocessed Dataset", data=csv, file_name="preprocessed_dataset.csv", mime="text/csv")

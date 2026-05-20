import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────

def load_data(filepath):
    """
    Load a CSV or Excel file and return a DataFrame.
    Supports .csv, .xls, .xlsx
    """
    if filepath.name.endswith(".csv"):
        df = pd.read_csv(filepath)
    elif filepath.name.endswith((".xls", ".xlsx")):
        df = pd.read_excel(filepath)
    else:
        raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")
    return df


# ─────────────────────────────────────────────
# 2. BASIC DATASET INFO
# ─────────────────────────────────────────────

def get_dataset_info(df):
    """
    Returns a dictionary of basic dataset information:
    - shape, column names, data types, null counts, class distribution
    """
    info = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
        "total_nulls": int(df.isnull().sum().sum()),
    }
    return info


# ─────────────────────────────────────────────
# 3. HANDLE MISSING VALUES
# ─────────────────────────────────────────────

def handle_missing_values(df):
    """
    Fills missing values:
    - Numeric columns  → filled with column median
    - Categorical columns → filled with column mode
    Returns the cleaned DataFrame and a summary of what was filled.
    """
    fill_summary = {}

    for col in df.columns:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            if df[col].dtype in ["float64", "int64"]:
                fill_val = df[col].median()
                df[col].fillna(fill_val, inplace=True)
                fill_summary[col] = f"{null_count} nulls filled with median ({fill_val})"
            else:
                fill_val = df[col].mode()[0]
                df[col].fillna(fill_val, inplace=True)
                fill_summary[col] = f"{null_count} nulls filled with mode ('{fill_val}')"

    return df, fill_summary


# ─────────────────────────────────────────────
# 4. ENCODE CATEGORICAL COLUMNS
# ─────────────────────────────────────────────

def encode_categorical(df, target_column="demand_level"):
    """
    Label-encodes all object/categorical columns including the target.
    Returns:
    - encoded DataFrame
    - dictionary of LabelEncoders (used later for inverse transform in prediction)
    - encoded target column name
    """
    encoders = {}
    df_encoded = df.copy()

    categorical_cols = df_encoded.select_dtypes(include=["object"]).columns.tolist()

    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        encoders[col] = le

    return df_encoded, encoders


# ─────────────────────────────────────────────
# 5. FEATURE SCALING
# ─────────────────────────────────────────────

def scale_features(X_train, X_test):
    """
    Applies StandardScaler to training and test feature sets.
    Scaler is fit on training data only to prevent data leakage.
    Returns scaled X_train, X_test, and the fitted scaler.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


# ─────────────────────────────────────────────
# 6. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────

def split_data(df, target_column="demand_level", test_size=0.2, random_state=42):
    """
    Splits the encoded DataFrame into training and testing sets.
    Default: 80% train, 20% test.
    Returns X_train, X_test, y_train, y_test, and feature column names.
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test, feature_names


# ─────────────────────────────────────────────
# 7. FULL PREPROCESSING PIPELINE
# ─────────────────────────────────────────────

def run_preprocessing(df, target_column="demand_level", test_size=0.2):
    """
    Runs the full preprocessing pipeline in order:
    1. Handle missing values
    2. Encode categorical columns
    3. Split into train/test sets
    4. Scale features

    Returns a dictionary with everything needed for model training and prediction.
    """
    # Step 1 — Handle missing values
    df, fill_summary = handle_missing_values(df)

    # Step 2 — Encode categorical columns
    df_encoded, encoders = encode_categorical(df, target_column)

    # Step 3 — Split data
    X_train, X_test, y_train, y_test, feature_names = split_data(
        df_encoded, target_column, test_size
    )

    # Step 4 — Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "encoders": encoders,
        "feature_names": feature_names,
        "fill_summary": fill_summary,
        "df_encoded": df_encoded,
        "df_raw": df,
    }
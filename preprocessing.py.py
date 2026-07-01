#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
===========================================================
Preprocessing Module – Cirrhosis Risk Diagnosis
===========================================================

Handles:
- Missing values
- Infinite values
- Encoding
- Feature alignment
- Scaling (fit on train only)

Designed to prevent pipeline errors seen in notebooks.
"""

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# -----------------------------
# CLEAN RAW DATA
# -----------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes infinities and standardizes missing values.
    """

    df = df.copy()

    # Replace infinite values
    df = df.replace([np.inf, -np.inf], np.nan)

    return df


# -----------------------------
# ENCODING
# -----------------------------
def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodes categorical variables for ML model.
    """

    df = df.copy()

    # Binary encoding
    binary_map = {
        "F": 1, "M": 0,
        "Y": 1, "N": 0
    }

    for col in ["Sex", "Ascites", "Hepatomegaly", "Spiders"]:
        if col in df.columns:
            df[col] = df[col].map(binary_map)

    # One-hot encoding for Edema
    if "Edema" in df.columns:
        df = pd.get_dummies(df, columns=["Edema"], drop_first=True)

    return df


# -----------------------------
# SPLIT FEATURES / TARGET
# -----------------------------
def split_features_target(df: pd.DataFrame, target_col: str = "Status"):
    """
    Splits dataset into X and y.
    """

    X = df.drop(columns=[target_col], errors="ignore")
    y = df[target_col]

    return X, y


# -----------------------------
# ALIGN COLUMNS (CRITICAL FIX)
# -----------------------------
def align_columns(train: pd.DataFrame, test: pd.DataFrame):
    """
    Ensures train and test have same feature columns.
    """

    test = test.reindex(columns=train.columns, fill_value=0)

    return train, test


# -----------------------------
# IMPUTATION + SCALING PIPELINE
# -----------------------------
def scale_data(X_train, X_test):
    """
    Handles missing values + scaling safely.
    """

    # Convert to DataFrame if needed
    if isinstance(X_train, np.ndarray):
        X_train = pd.DataFrame(X_train)
    if isinstance(X_test, np.ndarray):
        X_test = pd.DataFrame(X_test)

    # Replace infinities
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    # Imputation
    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    # Scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, scaler, imputer


# In[ ]:


# How to use it in your notebook

from preprocessing import (
    clean_data,
    encode_features,
    split_features_target,
    scale_data
)

df = clean_data(df)
df = encode_features(df)

X, y = split_features_target(df)

# split first
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_test, scaler, imputer = scale_data(X_train, X_test)


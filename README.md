# 🧠 Neural Network – Cirrhosis Risk Diagnosis (DTA Framework)

## 📌 Overview

This project builds a neural network model to predict cirrhosis patient survival outcomes using clinical laboratory and demographic data. The workflow follows a **Discovery-to-Action (DTA)** framework:

- Discovery: Data cleaning, encoding, feature engineering
- Technical: Neural network training using TensorFlow/Keras
- Action: Clinical interpretation and deployment readiness assessment

---

## 🎯 Objective

Predict patient outcome:

- **0 = Death (D)**
- **1 = Survival (C / CL)**

The goal is to support early medical decision-making in cirrhosis risk assessment.

---

## 📊 Dataset

Two datasets are used:

### 1. Original Clinical Dataset
- Real-world inspired cirrhosis dataset structure
- Contains missing values and categorical variables

### 2. Synthetic Dataset (20,000 rows)
- Generated using probabilistic clinical relationships
- Includes:
  - Age-dependent disease severity
  - Correlated lab values (bilirubin, albumin, copper, etc.)
  - Binary clinical indicators (ascites, edema, hepatomegaly)
- Explicitly labeled as synthetic (NOT real patient data)

---

## ⚙️ Data Preprocessing

Steps performed:

- Removal of missing values
- Encoding:
  - Binary: F/M, Y/N → 1/0
  - One-hot encoding for multi-class features (Edema)
- Dropping leakage columns:
  - ID
  - N_Days
  - Drug
- Feature scaling using `StandardScaler`

---

## 🧠 Model Architecture

A simple feedforward neural network:

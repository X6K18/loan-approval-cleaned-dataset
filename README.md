# Dataset Description

The dataset used in this project is designed for predicting loan approval status based on applicant financial information, employment details, credit score, and asset ownership.

After preprocessing and feature engineering, the dataset contains:

- **Total Samples:** 4,269
- **Total Features:** 18
- **Target Variable:** `loan_status`

---

# Dataset Features

| Feature | Description | Type |
|---|---|---|
| `loan_id` | Unique identifier for each loan application | int64 |
| `no_of_dependents` | Number of dependents supported by the applicant | int64 |
| `education` | Encoded education level | int64 |
| `self_employed` | Self-employment status | int64 |
| `income_annum` | Annual income of applicant | int64 |
| `loan_amount` | Requested loan amount | int64 |
| `loan_term` | Loan repayment duration | int64 |
| `cibil_score` | Credit score of applicant | int64 |
| `residential_assets_value` | Value of residential assets | int64 |
| `commercial_assets_value` | Value of commercial assets | int64 |
| `luxury_assets_value` | Value of luxury assets | int64 |
| `bank_asset_value` | Bank asset value | int64 |
| `loan_status` | Loan approval status (Target Variable) | int64 |
| `total_assets_value` | Combined value of all assets | int64 |
| `loan_to_income_ratio` | Ratio between loan amount and income | float64 |
| `assets_to_loan_ratio` | Ratio between total assets and loan amount | float64 |
| `income_per_dependent` | Income allocated per dependent | float64 |
| `loan_per_term` | Loan burden distributed across loan term | float64 |

---

# Data Preprocessing Techniques

Several preprocessing techniques were applied to improve data quality and model performance.

---

# 1. Missing Value Handling

The dataset was checked for missing values using:

```python
df.isnull().sum()
```

Result:

- No missing values were found in the dataset.
- No imputation techniques were required.

---

# 2. Categorical Encoding

Machine Learning models require numerical input, therefore categorical variables were converted into numerical values.

## Encoded Columns

### Education

| Original Value | Encoded Value |
|---|---|
| Graduate | 1 |
| Not Graduate | 0 |

### Self Employed

| Original Value | Encoded Value |
|---|---|
| Yes | 1 |
| No | 0 |

### Loan Status

| Original Value | Encoded Value |
|---|---|
| Approved | 1 |
| Rejected | 0 |

Example implementation:

```python
df["education"] = df["education"].map({
    "Graduate": 1,
    "Not Graduate": 0
})

df["self_employed"] = df["self_employed"].map({
    "Yes": 1,
    "No": 0
})

df["loan_status"] = df["loan_status"].map({
    "Approved": 1,
    "Rejected": 0
})
```

---

# 3. Feature Engineering

Feature engineering was performed to create more meaningful financial indicators from existing features.

---

## 3.1 Total Assets Value

A new feature was created by combining all asset categories into a single variable.

```python
df["total_assets_value"] = (
    df["residential_assets_value"] +
    df["commercial_assets_value"] +
    df["luxury_assets_value"] +
    df["bank_asset_value"]
)
```

Purpose:

- Represents the applicant’s total financial strength.
- Helps the model better evaluate collateral capability.

---

## 3.2 Loan to Income Ratio

Measures how large the requested loan is compared to annual income.

```python
df["loan_to_income_ratio"] = (
    df["loan_amount"] /
    df["income_annum"]
)
```

Purpose:

- Detects high-risk borrowers.
- Higher values indicate larger financial burden.

---

## 3.3 Assets to Loan Ratio

Measures the relationship between owned assets and requested loan amount.

```python
df["assets_to_loan_ratio"] = (
    df["total_assets_value"] /
    df["loan_amount"]
)
```

Purpose:

- Indicates the applicant’s ability to secure the loan.
- Higher ratios generally imply lower lending risk.

---

## 3.4 Income per Dependent

Calculates available income relative to family responsibilities.

```python
df["income_per_dependent"] = (
    df["income_annum"] /
    (df["no_of_dependents"] + 1)
)
```

Purpose:

- Estimates financial pressure caused by dependents.
- Helps evaluate repayment stability.

---

## 3.5 Loan per Term

Measures loan burden distributed across repayment duration.

```python
df["loan_per_term"] = (
    df["loan_amount"] /
    df["loan_term"]
)
```

Purpose:

- Represents repayment pressure over time.
- Useful for understanding installment intensity.

---

# 4. Feature Scaling

Feature scaling was applied using `StandardScaler`.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
```

Purpose:

- Standardizes feature ranges.
- Prevents features with large numerical values from dominating the model.
- Improves performance for distance-based and gradient-based algorithms.

---

# 5. Train-Test Split

The dataset was divided into training and testing sets.

- **70% Training Data**
- **30% Testing Data**

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)
```

Purpose:

- Training set is used to train the model.
- Testing set is used to evaluate generalization performance on unseen data.

---

# Final Dataset Summary

After preprocessing and feature engineering:

| Information | Value |
|---|---|
| Total Samples | 4,269 |
| Total Features | 18 |
| Numerical Features | 18 |
| Missing Values | 0 |
| Engineered Features | 5 |
| Train/Test Split | 70/30 |

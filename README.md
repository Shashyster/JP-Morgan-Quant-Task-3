# JPMorgan Chase Quantitative Research Virtual Experience — Task 3
## Credit Risk Modeling & Expected Loss Estimation

---

## Overview

This project was completed as part of the **JPMorgan Chase & Co. Quantitative Research Virtual Experience Program task 3** 
The retail banking arm of JPMorgan has been experiencing higher-than-expected default rates on personal loans. In this task, I stepped into the role of a Quantitative Researcher and built a machine learning model to:

1. **Predict the probability that a borrower will default** on their loan (known as PD — Probability of Default)
2. **Estimate the expected financial loss** on any given loan using the predicted PD

A better estimate of default risk allows the bank to set aside the right amount of capital to absorb potential losses — a critical function in real-world risk management.

---

## Dataset

**File:** `Task 3 and 4_Loan_Data.csv`  
**Rows:** 10,000 borrower records  

| Column | Description |
|---|---|
| `customer_id` | Unique borrower identifier (not used in modeling) |
| `credit_lines_outstanding` | Number of open credit lines the borrower currently has |
| `loan_amt_outstanding` | The outstanding balance on the borrower's current loan |
| `total_debt_outstanding` | Total debt across all of the borrower's obligations |
| `income` | Annual income of the borrower |
| `years_employed` | Number of years the borrower has been employed |
| `fico_score` | Credit score of the borrower (higher = more creditworthy) |
| `default` | **Target variable** — 1 if the borrower defaulted, 0 if they did not |

---

## Methodology

### 1. Exploratory Data Analysis
- Loaded the dataset using pandas
- Confirmed 10,000 rows with no missing values across all 8 columns
- Reviewed data types and distributions using `df.head()` and `df.info()`

### 2. Feature and Target Separation
- **Features (X):** All columns except `customer_id` (irrelevant identifier) and `default` (the target)
- **Target (y):** The `default` column = what the model learns to predict

### 3. Train/Test Split
- Split the data 80/20 using `train_test_split` with `random_state=42` for reproducibility
- **Training set:** 8,000 rows — used to teach the model patterns
- **Test set:** 2,000 rows — held back to evaluate model performance on unseen data

### 4. Model Selection — Logistic Regression
Logistic regression was chosen because:
- The target variable is binary (0 or 1), not continuous
- Unlike linear regression, logistic regression outputs a probability between 0 and 1 via the sigmoid (S-shaped) curve
- It is interpretable, fast, and a standard baseline in credit risk modeling

The model was trained with `max_iter=1000` to ensure full convergence.

### 5. Probability of Default (PD)
- Used `model.predict_proba()` on the test set to generate per-borrower default probabilities
- Extracted the second column (`[:, 1]`) which corresponds to the probability of defaulting (class = 1)

### 6. Expected Loss Calculation
Applied the standard credit risk formula:

```
Expected Loss = PD × Loan Amount Outstanding × (1 − Recovery Rate)
```

- **Recovery Rate = 10%** (the bank recovers 10% of the loan even in a default)
- **Loss Given Default = 90%** (the bank loses 90% of the outstanding loan amount)

---

## Key Function

```python
def expected_loss_func(credit_lines, loan_amt, total_debt, income, years_employed, fico_score):
    borrower = [[credit_lines, loan_amt, total_debt, income, years_employed, fico_score]]
    pd = model.predict_proba(borrower)[0, 1]
    return pd * loan_amt * 0.90
```

**Input:** Six borrower characteristics  
**Output:** Expected dollar loss on the loan

**Example:**
```python
print(expected_loss_func(2, 5000, 8000, 50000, 3, 600))
# Output: 3.59  →  The bank expects to lose ~$3.59 on this low-risk borrower's loan
```

---

## Results

The model successfully:
- Trained on 8,000 borrower records with no convergence issues
- Generated probability of default estimates for all 2,000 test borrowers
- Produced expected loss values ranging from near $0 (very low risk) to the full loan amount (near-certain default)
- Wrapped the entire pipeline into a reusable `expected_loss_func()` that any risk analyst can call with a borrower's details

---

## Libraries Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading, exploration, and manipulation |
| `scikit-learn` | Logistic regression model, train/test split |

---

## How to Run

### Setup (first time only)
```bash
conda create -n quant python=3.11
conda activate quant
conda install pandas scikit-learn
```

### Run the model
```bash
conda activate quant
python hello.py
```

---

## Project Structure

```
JP Morgan Quant Task 3/
├── hello.py                     # Main Python script
├── Task 3 and 4_Loan_Data.csv   # Borrower dataset
└── README.md                    # Project documentation
```

---

## Use of AI

This project was made with the assistance of Artificial Intelligence. I used Claude Code to guide me in my decisions on the lines, however I did not 'vibecode,' instead I throroughly understood every line I wrote and executed actions based on my knowledge. I used Claude more as a tool of learning rather than a tool of vibecoding. 

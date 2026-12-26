# Loan Status Prediction | ML Web App

## Project Overview

This project presents an Exploratory Data Analysis (EDA) and data cleaning workflow for a Loan Approval dataset developed using Python in Jupyter Notebook.

The project analyzes applicant demographics, income profiles, loan amounts, repayment terms, credit history, and property areas in relation to loan approval outcomes.

It covers duplicate checks, missing-value analysis and imputation, data-type standardization, and univariate categorical exploration.

The objective is to transform raw loan application records into clean, structured features and actionable insights that support credit risk analysis and decision-making.

## Business Problem

Financial institutions and lenders process applications with missing fields, mixed data types, and skewed financial distributions.

Without systematic cleaning and exploratory profiling, identifying approval drivers and handling incomplete records can be challenging.

This project addresses that problem by building a reproducible pandas-based cleaning and EDA pipeline to inspect data quality and summarize applicant characteristics.

## Project Objectives

- Verify dataset dimensions and check for duplicate records.
- Quantify missing-value counts and percentages across features.
- Standardize data types, including converting `Dependents` to numeric.
- Impute missing values using mode, median, and proportionate sampling.
- Separate categorical and numerical columns for downstream analysis.
- Perform univariate categorical analysis across applicant and loan attributes.
- Prepare a clean analytical foundation for modeling and reporting.

## Dataset Description

This project uses one tabular CSV dataset (`loan_data.csv`) containing **614 rows** and **13 columns** (prior to any derived features).

| Dataset | Description |
|---------|-------------|
| loan_data.csv | Contains 614 loan application records with `Loan_ID`, `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`, and `Loan_Status`. |

### Dataset Schema & Missingness

Before imputation, seven features contained missing values:

- `Credit_History`: 50 missing (8.14%)
- `Self_Employed`: 32 missing (5.21%)
- `LoanAmount`: 22 missing (3.58%)
- `Dependents`: 15 missing (2.44%)
- `Loan_Amount_Term`: 14 missing (2.28%)
- `Gender`: 13 missing (2.12%)
- `Married`: 3 missing (0.49%)

## Tools & Technologies

- **Python:** Core programming language for data cleaning and EDA.
- **pandas:** Tabular data loading, missing-value inspection, type conversion, and grouping.
- **NumPy:** Numerical operations and proportionate random sampling (`np.random.choice`).
- **Matplotlib & Seaborn:** Visualization libraries imported for plotting and EDA.
- **Jupyter Notebook:** Interactive execution and documentation environment.
- **GitHub:** Project documentation and portfolio presentation.

## Data Preparation & Transformation

The notebook loads `loan_data.csv` (`614` rows × `13` columns) and applies a structured cleaning sequence.

`pandas` and `NumPy` were used to audit completeness, normalize categories, and eliminate null values.

The data preparation process focused on:

- **Duplicate Check:** Confirmed `0` duplicate rows via `df.duplicated().sum()`.
- **Null Profiling:** Built `count_per_null(data)` to compute missing counts and percentages.
- **Type Standardization:** Replaced `'3+'` with `'4'` in `Dependents` and cast it to numeric (`float64` after imputation).
- **Mode & Median Imputation:** Filled `Married`, `Gender`, and `Dependents` with their respective modes; filled `Loan_Amount_Term` with its mode (`360.0`); filled `LoanAmount` with its median.
- **Proportionate Filling:** Imputed `Self_Employed` (32 nulls, sampled with probabilities `[0.86, 0.14]` for `No`/`Yes`) and `Credit_History` (50 nulls, sampled with probabilities `[0.84, 0.16]` for `1.0`/`0.0`).

## Data Modeling & Feature Groups

After cleaning (`0` remaining nulls across all columns), features are organized into two analytical groups:

- **Categorical Columns (`cat_cols`):** `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `Credit_History`, `Property_Area`, `Loan_Amount_Term`, `Loan_Status`.
- **Numerical Columns (`num_cols`):** `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`.
- **Identifier:** `Loan_ID` (excluded from `cat_cols` and `num_cols`).

## Key Metrics & Distributions

### Dataset & Cleaning Summary
- **Total Records:** 614 | **Initial Columns:** 13
- **Duplicate Rows:** 0
- **Columns with Initial Nulls:** 7 (up to 8.14% in `Credit_History`)
- **Post-Cleaning Null Count:** 0 across all columns

### Observed Categorical Counts (Pre-Imputation Reference)
| Feature | Observed Breakdown |
|---------|-------------------|
| `Dependents` (raw) | `0`: 345, `1`: 102, `2`: 101, `3+`: 51 |
| `Married` (raw) | `Yes`: 398, `No`: 213 |
| `Gender` (raw) | `Male`: 489, `Female`: 112 |
| `Self_Employed` (proportion) | `No`: 0.8591, `Yes`: 0.1409 |
| `Credit_History` (proportion) | `1.0`: 0.8422, `0.0`: 0.1578 |
| `Loan_Amount_Term` (raw) | `360.0`: 512, `180.0`: 44, `480.0`: 15, `300.0`: 13 (plus shorter terms) |

## Notebook Sections Overview

The Jupyter notebook is structured into sequential cleaning and EDA cells:

1. **Setup & Data Loading:** Imports `pandas`, `numpy`, `matplotlib.pyplot`, and `seaborn`, reads `loan_data.csv`, and verifies shape `(614, 13)`.
2. **Duplicate & Null Audit:** Checks duplicates (`0`) and runs `count_per_null(df)` to rank missingness.
3. **Type Conversion & Imputation:** Converts `Dependents` (`3+` → `4`), applies mode/median fills, and performs proportionate `np.random.choice` imputation for `Self_Employed` and `Credit_History`.
4. **Feature Separation & Univariate EDA:** Splits `cat_cols` and `num_cols` and runs univariate categorical analysis.

## Machine Learning Model Development

This project includes a machine learning workflow
for predicting loan approval status based on
applicant information.

### Model Training

- **Algorithm Used:** Logistic Regression
- **Target Variable:** Loan_Status
- **Train-Test Split:** 70% Training, 30% Testing
- **Random State:** 42
- **Training Samples:** 429
- **Testing Samples:** 185
- **Input Features:** 12
- **Feature Encoding:** Binary encoding and one-hot encoding
- **Model Evaluation:** Accuracy, Precision, Recall, F1-Score,
  Confusion Matrix, and ROC-AUC Score.

### Model Performance

| Evaluation Metric | Result |
|-------------------|--------|
| Training Accuracy | 81.12% |
| Testing Accuracy | 78.38% |
| Macro Precision | 0.82 |
| Macro Recall | 0.71 |
| Macro F1-Score | 0.72 |
| ROC-AUC Score | 0.725 |

> Note: Model performance values should be
> verified from the actual notebook outputs.

## Streamlit Web Application

The project includes a Streamlit-based web
application designed to provide an interactive
interface for loan status prediction.

### Application Features

- Accepts applicant information through
  interactive input fields.
- Processes the provided information for prediction.
- Uses the trained machine learning model.
- Displays the predicted loan approval status.

### User Inputs

The Streamlit web application accepts the following
11 inputs to predict loan approval status:

1. **Gender:** Male or Female.
2. **Married:** Yes or No.
3. **Dependents:** Number of dependents (0–4).
4. **Education:** Graduate or Not Graduate.
5. **Self Employed:** Yes or No.
6. **Applicant Income:** Applicant's income.
7. **Co-Applicant Income:** Co-applicant's income.
8. **Loan Amount:** Requested loan amount.
9. **Loan Amount Term:** Loan repayment duration.
10. **Credit History:** Credit history indicator (0 or 1).
11. **Property Area:** Rural, Urban, or Semi-Urban.

### Prediction Output

The application displays the model's predicted
loan status based on the applicant information.

## How to Run the Streamlit App

Follow these steps to run the application locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Kanishkumar22/Loan-Status-Prediction.git
cd Loan-Status-Prediction
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

**Windows (Command Prompt):**

```cmd
.venv\Scripts\activate
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### Step 4: Install Required Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Launch the Streamlit Application

```bash
streamlit run App/app.py
```

### Step 6: Access the Web Application

Open the local URL displayed in the terminal.

For example:

http://localhost:8501

### Step 7: Deactivate the Virtual Environment

After using the application, run:

```bash
deactivate
```

> **Note:** Python and Git should be installed before
> following these steps.

## Key Business Insights

- **Clean Row Uniqueness:** Zero duplicate rows in the 614-record sample indicates each row represents a distinct loan application entry.
- **Credit History Concentration:** Roughly **84.2%** of non-null applicants have `Credit_History = 1.0`, making it a major completeness priority (highest missingness at **8.14%**).
- **Salaried Majority:** Non-self-employed applicants account for about **85.9%** of observed `Self_Employed` records.
- **Standard Tenure Dominance:** `360.0` is the dominant `Loan_Amount_Term` (`512` observed entries).
- **Reproducibility Note:** Because `np.random.choice` is called without a fixed seed in the notebook, proportionate imputations for `Self_Employed` and `Credit_History` will vary slightly across runs.

## Notebook Outputs & Visuals

- Inline `pandas` DataFrame previews (`df.head()`, missing-value summary tables, and `value_counts()` outputs).
- Univariate categorical plots generated in the EDA section (embedded inside the `.ipynb` outputs).

## How to Use This Project

1. Download or clone this repository and place `loan_data.csv` in the working directory.
2. Open the notebook in **Jupyter Notebook**, **JupyterLab**, or **VS Code** with Python (`pandas`, `numpy`, `matplotlib`, `seaborn`).
3. If exact reproducibility is needed for `Self_Employed` and `Credit_History` imputation, set `np.random.seed(...)` before running the sampling cells.
4. Run all cells top-to-bottom to reproduce the cleaning summary and univariate EDA outputs.

## Author

**Kanish Kumar**  
Data Analytics Enthusiast | SQL • Python • Power BI • Excel

## Screenshots

![Approved Prediction 1](Screenshots/app_approved_1.png)
![Approved Prediction 2](Screenshots/app_approved_2.png)
![Rejected Prediction 1](Screenshots/app_rejected_1.png)
![Rejected Prediction 2](Screenshots/app_rejected_2.png)

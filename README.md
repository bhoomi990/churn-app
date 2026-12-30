# Telecom Customer Churn Prediction

An interactive Streamlit application that estimates the probability of customer churn using a Random Forest classifier trained on the Telco Customer Churn dataset.

## Overview

The app demonstrates a complete tabular machine-learning workflow: data validation, preprocessing with a scikit-learn pipeline, model training, held-out evaluation, and interactive prediction.

### Key features

- Interactive customer input form built with Streamlit
- Random Forest classifier with class balancing
- One-hot encoding for categorical variables
- Stratified 80/20 train-test split with a fixed random seed
- Test accuracy, F1-score, and ROC-AUC displayed in the app
- Estimated churn probability for a customer profile
- Cached model training during the Streamlit session

## Tech stack

Python · Streamlit · pandas · scikit-learn

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface, training pipeline, evaluation, and prediction |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Input dataset |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes local environment and cache files |

## Run locally

```bash
git clone https://github.com/bhoomi990/churn-app.git
cd churn-app
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed in your terminal.

## How the model works

1. Loads the CSV dataset and validates the required columns.
2. Converts `TotalCharges` to numeric values and removes incomplete rows.
3. Separates the target (`Churn`) from the selected customer features.
4. One-hot encodes categorical features in a scikit-learn pipeline.
5. Trains a class-balanced Random Forest on a stratified training split.
6. Evaluates predictions on the held-out test set using accuracy, F1-score, and ROC-AUC.
7. Accepts customer details and displays the model's estimated churn probability.

## Notes and limitations

- The displayed metrics describe one held-out split of this dataset; they are not evidence of performance on every customer population.
- The prediction form asks for the customer's actual accumulated `TotalCharges`; it should not be estimated as tenure multiplied by monthly charges.
- The model is trained when the app session starts. A future production-oriented version could use a separately validated, versioned model artifact.
- The probability is a model estimate, not a guarantee that a customer will churn.
- This is an educational project and should not be the sole basis for real customer decisions.

## Author

**Bhoomi Jain** · [GitHub](https://github.com/bhoomi990)

# Telecom Customer Churn Prediction

A Streamlit application that estimates the probability of customer churn using a Random Forest classifier trained on the Telco Customer Churn dataset.

The project demonstrates a practical machine-learning workflow: preparing tabular data, encoding categorical features, training a model through a scikit-learn pipeline, and collecting customer attributes through a simple web interface.

## Features

- Interactive Streamlit interface for entering customer details
- Random Forest classification model
- One-hot encoding for categorical variables
- scikit-learn preprocessing and modelling pipeline
- Churn probability displayed for the entered customer profile
- Cached model training during the app session

## Tech stack

- Python
- Streamlit
- pandas
- scikit-learn

## Project files

| File | Description |
|---|---|
| `app.py` | Streamlit interface and model-training/prediction workflow |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset used by the application |
| `requirements.txt` | Python dependencies |

## Run locally

Make sure Python is installed, then run:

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

Install dependencies and launch the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that address in your browser.

## How it works

1. The app loads the Telco customer CSV file from the project directory.
2. It converts `TotalCharges` to a numeric value and removes rows where that value is missing.
3. Categorical columns are one-hot encoded using `OneHotEncoder`.
4. A Random Forest model is trained using a stratified train/test split.
5. Entered customer attributes are passed to the trained pipeline.
6. The app displays the predicted churn probability.

## Current limitations and next improvements

- The app currently reports test accuracy only. Add precision, recall, F1-score, ROC-AUC, and a confusion matrix for a more complete evaluation.
- The prediction form estimates `TotalCharges` as `tenure × MonthlyCharges`; this is an approximation and may differ from the dataset's actual billing total.
- The model is trained when the app session starts. A future version could train and validate the model separately, then load a saved model artifact.
- Add input validation, model explainability, and a deployed demo link.
- Document the dataset's source and licensing.

## Author

**Bhoomi Jain**  
GitHub: [@bhoomi990](https://github.com/bhoomi990)

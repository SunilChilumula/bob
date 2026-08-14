# Salary Prediction using Linear Regression

A simple machine learning project that predicts **salary based on years of experience** using **Simple Linear Regression**.

The original notebook loads `Salary.csv`, performs basic data inspection, splits the data into training and testing sets, trains a `LinearRegression` model, evaluates it using MAE, MSE, RMSE and R², visualizes the regression line, and predicts salary for a given experience level. fileciteturn0file0 fileciteturn1file0

## Project Overview

### Objective

Build a regression model that estimates an employee's salary from their years of professional experience.

### Dataset

The project uses `Salary.csv` with two columns:

- `YearsExperience` — number of years of experience
- `Salary` — salary value

The notebook contains **35 records** and no missing values in these two columns. fileciteturn0file0

### Machine Learning Model

- Algorithm: **Linear Regression**
- Feature: `YearsExperience`
- Target: `Salary`
- Test size: **20%**
- Random state: **42**

The notebook uses `train_test_split`, trains `LinearRegression`, and evaluates predictions with MAE, MSE, RMSE and R². fileciteturn1file0

## Model Results

The results recorded in the notebook are:

| Metric | Value |
|---|---:|
| MAE | 6692.36 |
| MSE | 55761791.31 |
| RMSE | 7467.38 |
| R² Score | 0.8914 |

These values are from the notebook's existing run. fileciteturn1file0

## Streamlit App

`app.py` converts the notebook workflow into an interactive Streamlit application.

Features:

- View the salary dataset
- Upload a custom `Salary.csv`
- Display dataset statistics
- Train the Linear Regression model
- Display MAE, MSE, RMSE and R²
- Visualize the regression line
- Enter years of experience
- Get a predicted salary

## Project Structure

```text
salary-prediction/
│
├── app.py
├── Salary.csv
├── requirements.txt
├── README.md
└── demo_py.ipynb
```

## Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd salary-prediction
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

### macOS/Linux

```bash
source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the App

Make sure `Salary.csv` is in the same directory as `app.py`.

Then run:

```bash
streamlit run app.py
```

The app will open in your browser.

You can also upload the CSV directly from the Streamlit sidebar.

## Example

For **5 years of experience**, the original notebook predicts approximately:

```text
71972.46
```

This value comes from the trained model in the provided notebook. fileciteturn2file0

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit

## Files

- `demo_py.ipynb` — original Google Colab/Jupyter notebook
- `app.py` — Streamlit application
- `Salary.csv` — input dataset
- `requirements.txt` — Python dependencies
- `README.md` — project documentation

## Disclaimer

This is an educational machine learning project. Salary predictions are estimates produced from the supplied dataset and should not be treated as actual compensation offers.

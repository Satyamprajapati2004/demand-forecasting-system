
# End-to-End Demand Forecasting System

## Project Overview

The **End-to-End Demand Forecasting System** is an advanced Machine Learning and Time Series Forecasting project designed to predict future sales demand using historical sales data.

The project implements and compares multiple forecasting algorithms, including **ARIMA, Prophet, XGBoost, and LSTM**, to identify an effective model for demand prediction.

The system includes data preprocessing, exploratory data analysis, feature engineering, model training, and performance evaluation using RMSE, MAE, and MAPE.

The selected forecasting model generates future demand predictions through an interactive **Streamlit Web Application**. The project also includes **MLflow for experiment tracking** and **Docker for containerization**.

---

# Project Objectives

The main objectives of this project are:

* Analyze historical sales and demand patterns.
* Develop an end-to-end time-series forecasting pipeline.
* Perform data cleaning and preprocessing.
* Identify trends and seasonality.
* Engineer lag-based and rolling-window features.
* Implement multiple forecasting algorithms.
* Compare statistical, machine learning, and deep learning models.
* Evaluate model performance using RMSE, MAE, and MAPE.
* Generate future sales forecasts.
* Build an interactive Streamlit dashboard.
* Track experiments using MLflow.
* Containerize the application using Docker.

---

# System Architecture

```text
             Historical Sales Dataset
                       |
                       v
                Data Preprocessing
                       |
                       v
                Exploratory Data Analysis
                       |
                       v
                Feature Engineering
                       |
                       v
          +------------+------------+
          |            |            |
          v            v            v
        ARIMA        Prophet      XGBoost
                                     |
                                     v
                                    LSTM
          |            |            |
          +------------+------------+
                       |
                       v
                Model Evaluation
                RMSE / MAE / MAPE
                       |
                       v
                 Best Model Selection
                       |
                       v
                Future Forecasting
                       |
                       v
                Streamlit Dashboard
                       |
                       v
                 Demand Prediction
```

---

# Problem Statement

Demand forecasting is an important task in business planning, inventory management, supply chain optimization, and sales strategy.

Businesses need to estimate future product demand to make better decisions about inventory, production, purchasing, and resource allocation.

Historical sales data often contains complex patterns such as trends, weekly seasonality, yearly seasonality, and unexpected fluctuations.

The objective of this project is to develop a machine learning system that analyzes historical sales data and predicts future demand using statistical forecasting, machine learning, and deep learning techniques.

---

# Dataset

The project uses a sales time-series dataset containing historical sales information.

A reproducible sample dataset generator is included in the repository to make the project runnable without an external dataset.

The generated sample data contains daily sales observations with:

* Sales trends
* Weekly seasonality
* Yearly seasonality
* Promotional effects
* Random variations

For practical business forecasting, the sample dataset can be replaced with a real-world retail or sales dataset.

## Dataset Features

| Feature | Description |
|---|---|
| `date` | Date of sales observation |
| `sales` | Daily sales or demand |
| `promo` | Promotional indicator |

**Target Variable:** `sales`

---

# Tools & Technologies

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-EC6B23?style=for-the-badge&logo=xgboost&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Prophet](https://img.shields.io/badge/Prophet-4267B2?style=for-the-badge&logo=meta&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)

---

# Machine Learning Models

## 1. ARIMA

ARIMA (AutoRegressive Integrated Moving Average) is a statistical forecasting model used for time-series prediction.

It captures temporal relationships through autoregression, differencing, and moving averages.

## 2. Prophet

Prophet is a forecasting framework designed to model:

* Long-term trends
* Weekly seasonality
* Yearly seasonality
* Holiday effects when configured

## 3. XGBoost

XGBoost is a gradient boosting algorithm used for supervised machine learning.

The model uses engineered features such as:

* Lag features
* Rolling averages
* Rolling standard deviation
* Day of week
* Day of month
* Month
* Quarter
* Day of year

## 4. LSTM

Long Short-Term Memory (LSTM) is a recurrent neural network designed to learn sequential dependencies.

It processes historical sales sequences to identify temporal patterns and generate future demand predictions.

---

# Machine Learning Workflow

```text
Data Loading
     |
     v
Data Exploration
     |
     v
Data Preprocessing
     |
     v
Time Series Analysis
     |
     v
Feature Engineering
     |
     v
Chronological Train/Test Split
     |
     v
Model Training
     |
     v
Forecast Generation
     |
     v
Model Evaluation
     |
     v
Best Model Selection
     |
     v
Future Demand Forecasting
```

---

# 1. Data Loading

The sales dataset is loaded using Pandas.

The system reads the date and sales columns, converts dates into datetime format, and prepares the data for time-series analysis.

The pipeline also handles duplicate dates and missing daily observations.

---

# 2. Data Preprocessing

The preprocessing workflow includes:

* Loading historical sales data.
* Converting date columns into datetime format.
* Handling invalid and missing values.
* Aggregating duplicate dates.
* Sorting observations chronologically.
* Creating a continuous daily time index.
* Preparing the target variable for forecasting.

---

# 3. Exploratory Data Analysis

Exploratory Data Analysis helps understand historical sales behavior.

The analysis focuses on:

* Daily sales distribution.
* Sales trends over time.
* Weekly seasonality.
* Monthly and yearly patterns.
* Sales fluctuations.
* Demand variations.

---

# 4. Feature Engineering

Feature engineering transforms historical sales observations into useful machine learning inputs.

### Lag Features

```text
lag_1
lag_7
lag_14
lag_28
```

### Rolling Window Features

```text
rolling_mean_7
rolling_mean_14
rolling_mean_28

rolling_std_7
rolling_std_14
rolling_std_28
```

### Calendar Features

```text
dayofweek
dayofmonth
month
quarter
dayofyear
weekofyear
```

---

# 5. Model Training

The dataset is divided into training and testing subsets using a chronological split.

The project compares:

* Seasonal Naive Baseline
* ARIMA
* Prophet
* XGBoost
* LSTM

The seasonal naive baseline provides a reference point for evaluating forecasting models.

---

# 6. Model Evaluation

Model performance is evaluated using three regression metrics.

### Root Mean Squared Error (RMSE)

Measures the magnitude of prediction errors while penalizing larger errors.

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted sales.

### Mean Absolute Percentage Error (MAPE)

Measures prediction error as a percentage of actual values. Zero-valued actual observations are excluded.

The model comparison results are saved in:

```text
reports/metrics.csv
```

The best available model is selected based on the lowest holdout RMSE.

> Actual performance values are generated by running the pipeline. No fixed accuracy or performance score is assumed.

---

# Streamlit Web Application

The project includes an interactive Streamlit dashboard for demand forecasting.

The application allows users to:

* Upload a sales CSV dataset.
* Select date and target columns.
* Explore historical sales data.
* Select a forecasting model.
* Evaluate model performance.
* Generate future demand forecasts.
* Visualize historical and predicted sales.
* Download forecast results as a CSV file.

## Forecasting Horizons

The application supports configurable forecasting periods:

* 7 days
* 30 days
* 60 days
* 90 days

---

# Real-Time Prediction Workflow

```text
User Uploads Sales Dataset
           |
           v
     Data Processing
           |
           v
    Select Forecast Model
           |
           v
    Historical Sales Data
           |
           v
     Forecasting Model
           |
           v
    Future Demand Prediction
           |
           v
    Interactive Visualization
           |
           v
       Download Results
```

---

# MLflow Experiment Tracking

MLflow is included for tracking machine learning experiments.

When enabled, the pipeline records:

* Model name
* Forecasting horizon
* Test split configuration
* RMSE
* MAE
* MAPE

Enable MLflow tracking using:

```bash
python -m src.run_pipeline --mlflow
```

Experiment tracking data is stored locally in the `mlruns/` directory.

---

# Docker Deployment

Docker is included to containerize the Streamlit application.

The project provides:

```text
Dockerfile
docker-compose.yml
```

Build and run the application:

```bash
docker compose up --build
```

Access the application:

```text
http://localhost:8501
```

---

# Project Structure

```text
demand-forecasting-system/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   │   └── sales.csv
│   └── processed/
│
├── models/
│
├── reports/
│
├── scripts/
│   └── generate_sample_data.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── models.py
│   ├── evaluate.py
│   └── run_pipeline.py
│
├── tests/
│   └── test_pipeline.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

# How to Run Locally

## 1. Clone the Repository

```bash
git clone https://github.com/Satyamprajapati2004/demand-forecasting-system.git
```

## 2. Navigate into the Project

```bash
cd demand-forecasting-system
```

## 3. Create a Virtual Environment

```bash
py -m venv .venv
```

## 4. Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

## 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Generate Sample Dataset

```bash
python scripts/generate_sample_data.py
```

## 7. Run Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

## 8. Run Complete Forecasting Pipeline

```bash
python -m src.run_pipeline --data data/raw/sales.csv --date-col date --target-col sales --horizon 30
```

## 9. Run Tests

```bash
pytest -v
```

---

# Key Features

* End-to-end time-series forecasting pipeline.
* Historical sales data preprocessing.
* Exploratory data analysis.
* Lag-based feature engineering.
* Rolling-window statistical features.
* Seasonal naive baseline.
* ARIMA forecasting.
* Prophet forecasting.
* XGBoost machine learning.
* LSTM deep learning.
* Chronological train/test splitting.
* RMSE, MAE, and MAPE evaluation.
* Automatic best-model selection.
* Future demand prediction.
* Interactive Streamlit dashboard.
* MLflow experiment tracking.
* Docker containerization.
* Forecast CSV export.
* Automated testing.

---

# Business & Practical Applications

Demand forecasting can support several business activities:

* Retail sales forecasting.
* Inventory planning.
* Supply chain optimization.
* Product demand estimation.
* Purchasing decisions.
* Production planning.
* Sales trend analysis.
* Resource allocation.
* Business performance analysis.

The system can help businesses make data-driven decisions by estimating future demand from historical sales patterns.

---

# Future Enhancements

## Advanced Forecasting

Future versions could include:

* SARIMA and SARIMAX.
* LightGBM.
* Temporal Fusion Transformer.
* N-BEATS.
* Multi-step forecasting.
* Multi-product demand forecasting.

## Advanced Feature Engineering

Additional features could include:

* Promotional campaigns.
* Product pricing.
* Holiday calendars.
* Weather information.
* Store-level demand.
* Product-level demand.
* External economic indicators.

## Model Improvements

Potential improvements include:

* Hyperparameter optimization.
* Walk-forward validation.
* Time-series cross-validation.
* Prediction interval estimation.
* Automated model retraining.
* Model drift monitoring.

## Dashboard Improvements

Future dashboard enhancements could include:

* Interactive sales filters.
* Product-level forecasting.
* Store-level forecasting.
* Actual vs. predicted comparison.
* Forecast confidence intervals.
* Inventory recommendations.
* Advanced business analytics.

---

# Project Information

**Project Name:** End-to-End Demand Forecasting System

**Project Type:** Machine Learning & Time Series Forecasting

**Domain:** Data Science & Predictive Analytics

**Machine Learning Task:** Time Series Forecasting

**Algorithms:** ARIMA, Prophet, XGBoost, LSTM

**Baseline:** Seasonal Naive Forecasting

**Evaluation Metrics:** RMSE, MAE, MAPE

**Programming Language:** Python

**Web Framework:** Streamlit

**Experiment Tracking:** MLflow

**Containerization:** Docker

**Version Control:** Git & GitHub

---

# Skills Demonstrated

* Python Programming
* Data Analysis
* Data Preprocessing
* Exploratory Data Analysis
* Time Series Analysis
* Statistical Forecasting
* Machine Learning
* Deep Learning
* Feature Engineering
* Model Training
* Model Evaluation
* ARIMA
* Prophet
* XGBoost
* LSTM
* Pandas
* NumPy
* Scikit-Learn
* TensorFlow
* Streamlit
* MLflow
* Docker
* Git & GitHub

---

# License

This project is intended for educational, portfolio, and machine learning demonstration purposes.

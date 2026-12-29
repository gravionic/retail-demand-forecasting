# Retail Demand Forecasting

An end to end demand forecasting pipeline for the Corporación Favorita grocery dataset: exploratory analysis, time-series feature engineering, XGBoost and LightGBM models in comparison to simple baselines, and a 16-day recursive sales forecast (16 to 31 August 2017) for each store-product combination.

## Overview

Retaiers need to anticipate product demand across different stores to avoid overstocking and possible shortages. This project uses historical grocery sales from Corporación Favorita (an Ecuadorian supermarket chain, 54 stores) to:

- Understand how sales vary by day of week, month, store, product, promotion and holiday.
- Build machine learning models to predict product demand.
- Compare model performance against simple forecasting baselines.
- Generate daily sales forecasts for future store-product combinations.

---

## Dataset

The project uses the Corporación Favorita Grocery Sales Forecasting dataset from Kaggle.

The dataset contains historical grocery sales information across multiple stores and products along with additional information about store characteristics, promotions and holidays.

Dataset source: https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting


The following datasets were used:

- train.csv – Historical store-product sales.

- test.csv – Store-product combinations for which forecasts are required.

- stores.csv – Store location and classification information.

- holidays_events.csv – Holiday and event information.


The original training dataset contains over 125 million records.

---

## Project Structure
```
retail_demand_forecasting/
│
├── data
│
├── images
│
├── notebooks
│
├── README.md
│
└── requirement
```
---

## Installations


### Clone the repository

```bash
git clone https://github.com/gravionic/retail-demand-forecasting.git
cd retail-demand-forecasting
```

### Technologies

`Python` `Pandas` `NumPy` `Scikit-learn`  `Matplotlib` `XGBoost` `LightGBM`

```bash
pip install -r requirements.txt
```
---

## Approach

### Data Understanding and Cleaning

The training, store and holiday datasets were loaded and inspected to understand their structure, data types and missing values. The historical sales data was filtered to focus on the period from January 2016 onwards. Negative unit sales were replaced with zero, and the required store and holiday information was incorporated into the dataset.

### EDA (Key Findings)

- Sales have a strong weekly cycle: highest on Sunday and Saturday, lowest on Thursday. The autocorrelation is periodic in 7 days.
- Promoted items sell about 74% more per record. Holidays add only around 5% and the highest month is December.
- Stores and products vary enormously: the best store sells about ten times more than the worst and a few products account for the bulk of sales.

#### Supporting Visualizations

![notebook](images/weekly_plot.png)
![notebook](images/autocorrelation.png)
![notebook](images/promo.png)
![notebook](images/holidays.png)
![notebook](images/monthly.png)
![notebook](images/stores.png)


### Feature Engineering

Calendar and historical sales features were created to capture demand patterns. Calendar features include day of week, month, day of month, quarter and national holiday indicators.

Sales features were generated separately for each store-product combination as follows:

- Lag features: Lag 1, 7, and 14 previous sales observations.

- Rolling mean: Average sales of the last 7 and 14 observations.

- Rolling standard deviation: Sales variability over the last 7 and 14 observations.

- Promotion history: Number of promotion observations in the last 7 observations.

These features allow the models to learn recent demand levels, sales variability and repeating patterns.


### Model Development 

The data was divided chronologically into training and validation sets to maintain the time order. Two gradient boosting regression models (XGBoost and LightGBM) were trained on the engineered features, plus two baselines such as Lag-7 (the product's 7th previous sale) and Rolling Mean-7 (the average of its last 7 sales) for comparison.

### Model Evaluation

The models were evaluated based on MAE, RMSE, R² and WAPE.

MAE and WAPE were particularly useful to compare prediction errors and RMSE helped to assess larger errors. The baseline approaches were used as a reference to evaluate the performance gain achieved by the ML models.

| Model | MAE | RMSE | R² | WAPE (%) |
|---|---|---|---|---|
| **XGBoost** | **3.63** | 22.81 | 0.096 | **44.70** |
| LightGBM | 3.65 | 22.31 | 0.135 | 45.06 |
| Rolling Mean-7 (baseline) | 3.97 | 18.68 | 0.394 | 48.96 |
| Lag-7 (baseline) | 4.74 | 24.54 | -0.046 | 58.41 |

### Final Model Selection

XGBoost achieved the lowest MAE and WAPE, while LightGBM performed slightly better in RMSE and R².

XGBoost was selected for the final forecasting stage because MAE and WAPE were prioritised for this demand forecasting task.

![notebook](images/xgboost.png)

### Recursive Forecasting

The selected XGBoost model was retrained using all available historical training data. Predictions were generated one day at a time. After each prediction, the historical sales state was updated using the predicted values, which were then used to generate features for the next forecast date.

This process was repeated until forecasts were generated for all 16 days, from 16 to 31 August 2017. The notebook saves it to data/submission.csv with the columns **id, date, store_nbr, item_nbr, onpromotion and unit_sales**.

![notebook](images/forecast.png)

--- 

## Limitations

- Validation features use the real previous sales, while the 16-day forecast feeds its own predictions back in, so errors can accumulate over the horizon. The recursive forecast itself has not been backtested.
- The training data does not contain a complete daily record for every store-product combination. Lag and rolling features are therefore calculated over previous recorded observations rather than exact calendar days. 
- The holiday flag covers national holidays and events only. Local and regional holidays are not used.
- Store-product combinations without available historical state receive zero predictions as a fallback.

---

## Future Improvements

- Evaluate recursive forecast accuracy using a dedicated multi-step backtesting approach.
- Explore and add other demand related features sucha as oil prices and transaction counts.
- Further hyperoparameter tuning and optimizing the model performance.




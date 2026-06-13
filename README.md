# Traffic Demand Prediction using Spatiotemporal and Environmental Data

## Overview

This project implements an end-to-end machine learning pipeline for predicting traffic demand using spatiotemporal, geographical, and environmental features. The solution combines extensive exploratory data analysis (EDA), advanced feature engineering, and gradient-boosted decision trees to accurately model traffic patterns across different regions and time intervals.

The model is built using CatBoostRegressor and leverages temporal, spatial, and categorical information to capture complex demand dynamics while remaining robust to missing values and distribution shifts.

## Key Features

### Exploratory Data Analysis (EDA)

* Analyzed feature distributions, missing values, and target behavior.
* Identified significant predictors using Mutual Information scores.
* Detected train-test covariate shifts using the Kolmogorov-Smirnov (KS) test.
* Investigated spatial and temporal demand patterns across regions and time intervals.

### Feature Engineering

* Extracted temporal features from timestamps (hour, minute, total minutes).
* Applied cyclical encoding using sine and cosine transformations for time-based features.
* Decoded geohashes into latitude and longitude coordinates.
* Implemented frequency encoding for high-cardinality geographical features.
* Applied Out-of-Fold Target Encoding with smoothing to reduce overfitting.
* Added missing value indicators and robust imputation strategies.

### Modeling

* Trained a GPU-accelerated CatBoostRegressor.
* Used 5-Fold Cross-Validation for reliable model evaluation.
* Employed regularization, Bayesian bootstrapping, and early stopping to improve generalization.
* Generated Out-of-Fold predictions and ensemble-based test predictions.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* SciPy
* CatBoost
* Geohash2

## Pipeline Workflow

1. Data Loading
2. Exploratory Data Analysis
3. Missing Value Treatment
4. Temporal Feature Engineering
5. Geospatial Feature Extraction
6. Frequency & Target Encoding
7. Cross-Validated Model Training
8. Prediction & Post-Processing

## Dataset

The dataset contains:
- 77,299 training samples
- 41,778 test samples
- 1,249 unique geohashes

Features include:
- Geographical location (Geohash)
- Temperature
- Weather
- Road Type
- Number of Lanes
- Landmarks
- Large Vehicle Indicators
- Timestamp Features

## Results

- 5-Fold Cross Validation
- CatBoostRegressor (GPU)
- Target Encoding
- Frequency Encoding
- Geohash Decoding
- Cyclical Time Features
- Robust handling of missing values and distribution shifts

## Results

The model successfully captures spatial and temporal demand variations through advanced feature engineering and gradient boosting techniques, achieving strong predictive performance under a cross-validation framework while maintaining robustness to distribution shifts and missing data.


This project demonstrates a production-oriented machine learning workflow for structured tabular data, integrating data analysis, feature engineering, model development, validation, and deployment-ready artifacts.

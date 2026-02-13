# Red Wine Quality Prediction Project Walkthrough

This document provides a detailed overview of the Red Wine Quality Prediction project, from data exploration to cloud deployment.

## 1. Project Objective
The goal of this project is to develop a robust regression model capable of predicting the quality of red wine (on a scale of 0-10) based on 11 objective chemical features.

## 2. Dataset Analysis
The dataset contains 1,599 observations of red wine. Key features include:
- **Alcohol Content**: One of the strongest predictors of quality.
- **Volatile Acidity**: High levels typically correlate with lower quality (vinegar taste).
- **Sulphates**: Often used as a preservative; correlated with higher quality in moderate amounts.
- **pH**: Measures the acidity/alkalinity of the wine.

## 3. Machine Learning Model
We implemented a **Random Forest Regressor** because:
- It handles non-linear relationships well.
- It is robust to outliers which are common in chemical measurements.
- It provides a balance between bias and variance without heavy tuning.

### Performance Summary:
- **MAE**: 0.42 (The model is off by less than half a point on average).
- **R² Score**: 0.54 (Explains 54% of the variance in quality).

## 4. Local Tools
- `train.py`: Allows users to retrain the model if the dataset is updated.
- `predict.py`: A command-line utility for quick, individual predictions.
- `app.py`: Launches a local web server to test the interface before deployment.

## 5. Deployment Strategy
The model is deployed to **Hugging Face Spaces** using the **Gradio** SDK. 
- **User Interface**: Uses sliders to prevent invalid inputs.
- **Backend**: Loads a serialized `StandardScaler` and `RandomForestRegressor` for consistent predictions.

## 6. Future Improvements
- **Feature Engineering**: Creating interactions between acidity and pH.
- **Hyperparameter Tuning**: Using `GridSearchCV` to optimize the Random Forest forest depth.
- **Deep Learning**: Experimenting with a simple MLP (Multi-Layer Perceptron) for potentially higher accuracy.

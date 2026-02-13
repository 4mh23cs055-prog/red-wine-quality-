import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os

def load_data(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    return df

def preprocess_data(df):
    print("Preprocessing data...")
    # Check for missing values
    if df.isnull().sum().sum() > 0:
        print("Missing values found. Filling with median.")
        df = df.fillna(df.median())
    
    X = df.drop('quality', axis=1)
    y = df['quality']
    
    return X, y

def train_model(X_train, y_train):
    print("Training Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R-squared: {r2:.4f}")
    
    return y_pred

def save_artifacts(model, scaler, results_dir='artifacts'):
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    model_path = os.path.join(results_dir, 'wine_quality_model.joblib')
    scaler_path = os.path.join(results_dir, 'scaler.joblib')
    
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Model saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")

def plot_results(y_test, y_pred, results_dir='artifacts'):
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Quality')
    plt.ylabel('Predicted Quality')
    plt.title('Actual vs Predicted Wine Quality')
    plt.savefig(os.path.join(results_dir, 'prediction_plot.png'))
    plt.close()
    print("Prediction plot saved to artifacts/prediction_plot.png")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, 'winequality-red.csv')
    
    df = load_data(data_path)
    X, y = preprocess_data(df)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = train_model(X_train_scaled, y_train)
    y_pred = evaluate_model(model, X_test_scaled, y_test)
    
    save_artifacts(model, scaler)
    plot_results(y_test, y_pred)

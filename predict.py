import pandas as pd
import joblib
import os
import sys

def predict_quality(input_data):
    """
    input_data: list of 11 feature values
    """
    artifacts_dir = 'artifacts'
    model_path = os.path.join(artifacts_dir, 'wine_quality_model.joblib')
    scaler_path = os.path.join(artifacts_dir, 'scaler.joblib')
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print("Error: Model or Scaler not found. Run train.py first.")
        return None
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    # Feature names from the dataset
    features = [
        'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
        'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
        'pH', 'sulphates', 'alcohol'
    ]
    
    input_df = pd.DataFrame([input_data], columns=features)
    input_scaled = scaler.transform(input_df)
    
    prediction = model.predict(input_scaled)
    return prediction[0]

if __name__ == "__main__":
    # Example values from the first row of the dataset
    # 7.4, 0.7, 0.0, 1.9, 0.076, 11.0, 34.0, 0.9978, 3.51, 0.56, 9.4
    if len(sys.argv) == 12:
        try:
            user_input = [float(x) for x in sys.argv[1:]]
            quality = predict_quality(user_input)
            print(f"Predicted Wine Quality: {quality:.2f}")
        except ValueError:
            print("Error: All inputs must be numeric.")
    else:
        print("Usage: python predict.py <fixed acidity> <volatile acidity> <citric acid> <residual sugar> <chlorides> <free sulfur dioxide> <total sulfur dioxide> <density> <pH> <sulphates> <alcohol>")
        print("Example: python predict.py 7.4 0.7 0.0 1.9 0.076 11.0 34.0 0.9978 3.51 0.56 9.4")

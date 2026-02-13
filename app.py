import gradio as gr
import pandas as pd
import joblib
import os

# Load model and scaler
artifacts_dir = 'artifacts'
model_path = os.path.join(artifacts_dir, 'wine_quality_model.joblib')
scaler_path = os.path.join(artifacts_dir, 'scaler.joblib')

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

def predict_wine_quality(fixed_acidity, volatile_acidity, citric_acid, residual_sugar, 
                         chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density, 
                         pH, sulphates, alcohol):
    
    # Create input dataframe
    features = [
        'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
        'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
        'pH', 'sulphates', 'alcohol'
    ]
    
    input_data = [[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, 
                   chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density, 
                   pH, sulphates, alcohol]]
    
    input_df = pd.DataFrame(input_data, columns=features)
    
    # Scale and predict
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)
    
    return round(prediction[0], 2)

# Create Gradio Interface
inputs = [
    gr.Slider(4.0, 16.0, value=7.4, label="Fixed Acidity"),
    gr.Slider(0.1, 1.6, value=0.7, label="Volatile Acidity"),
    gr.Slider(0.0, 1.0, value=0.0, label="Citric Acid"),
    gr.Slider(0.9, 15.5, value=1.9, label="Residual Sugar"),
    gr.Slider(0.01, 0.6, value=0.076, label="Chlorides"),
    gr.Slider(1.0, 72.0, value=11.0, label="Free Sulfur Dioxide"),
    gr.Slider(6.0, 289.0, value=34.0, label="Total Sulfur Dioxide"),
    gr.Slider(0.990, 1.005, value=0.9978, label="Density"),
    gr.Slider(2.7, 4.0, value=3.51, label="pH"),
    gr.Slider(0.3, 2.0, value=0.56, label="Sulphates"),
    gr.Slider(8.0, 15.0, value=9.4, label="Alcohol")
]

outputs = gr.Textbox(label="Predicted Wine Quality (Grade 3-8)")

app = gr.Interface(
    fn=predict_wine_quality,
    inputs=inputs,
    outputs=outputs,
    title="Red Wine Quality Predictor",
    description="Enter the chemical properties of the wine to predict its quality.",
    theme="soft"
)

if __name__ == "__main__":
    app.launch()

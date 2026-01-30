from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
with open('cancer_model.pkl', 'rb') as file:
    model = pickle.load(file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # 1. Get data from form
    features = [float(x) for x in request.form.values()]
    
    # 2. Convert to numpy array (reshape for single sample)
    final_features = [np.array(features)]
    
    # 3. Make prediction
    prediction = model.predict(final_features)
    
    # 4. Map result (0 = Malignant, 1 = Benign in this dataset)
    # Note: sklearn target 0 is usually Malignant, 1 is Benign. 
    # Let's verify with your specific dataset output, but generally:
    output = 'Benign (Safe)' if prediction[0] == 1 else 'Malignant (Cancerous)'

    return render_template('index.html', prediction_text=f'Result: The Tumor is likely {output}')

if __name__ == "__main__":
    app.run(debug=True)
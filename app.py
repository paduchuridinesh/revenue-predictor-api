import joblib
import pandas as pd
from flask import Flask, request, jsonify

# 1. Initialize the Flask Application
app = Flask(__name__)

# 2. Load the Trained Model
# This loads your .pkl file when the application starts.
model = joblib.load('model.pkl')

# 3. Define the Prediction Endpoint
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the JSON data from the request
        json_data = request.get_json()
        
        # Convert the JSON data into a pandas DataFrame
        # The column names must match the ones your model was trained on!
        features_df = pd.DataFrame(json_data)
        
        # Make a prediction using the loaded model
        prediction = model.predict(features_df)
        
        # Return the prediction as a JSON response
        return jsonify({'prediction': prediction.tolist()})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 4. Define the Health Check Endpoint
# This is the endpoint Nagios will use for monitoring.
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'ok'}), 200

# 5. Run the Flask Application
if __name__ == '__main__':
    # Gunicorn will be used to run this in production
    app.run(host='0.0.0.0', port=5000, debug=True)
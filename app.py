from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    df = pd.DataFrame(data)
    pred = model.predict(df)
    return jsonify({'prediction': pred.tolist()})

if __name__ == '__main__':
    app.run(debug=True)
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model      = joblib.load('model/spam_model.pkl')
vectorizer = joblib.load('model/vectorizer.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    vec    = vectorizer.transform([text])
    pred   = model.predict(vec)[0]
    proba  = model.predict_proba(vec)[0]

    confidence = round(float(np.max(proba)) * 100, 1)
    label      = 'SPAM' if pred == 1 else 'NOT SPAM'

    return jsonify({
        'label':      label,
        'confidence': confidence,
        'is_spam':    bool(pred == 1)
    })

if __name__ == '__main__':
    app.run(debug=True)
    
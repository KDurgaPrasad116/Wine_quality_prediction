from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

model    = pickle.load(open('model.pkl', 'rb'))
features = pickle.load(open('features.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        fixed_acidity        = float(request.form['fixed_acidity'])
        volatile_acidity     = float(request.form['volatile_acidity'])
        citric_acid          = float(request.form['citric_acid'])
        residual_sugar       = float(request.form['residual_sugar'])
        chlorides            = float(request.form['chlorides'])
        free_sulfur_dioxide  = float(request.form['free_sulfur_dioxide'])
        total_sulfur_dioxide = float(request.form['total_sulfur_dioxide'])
        density              = float(request.form['density'])
        pH                   = float(request.form['pH'])
        sulphates            = float(request.form['sulphates'])
        alcohol              = float(request.form['alcohol'])

        input_data = pd.DataFrame([[
            fixed_acidity, volatile_acidity, citric_acid,
            residual_sugar, chlorides, free_sulfur_dioxide,
            total_sulfur_dioxide, density, pH, sulphates, alcohol
        ]], columns=features)

        prediction  = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]

        if prediction == 1:
            result       = "Good Quality Wine"
            result_class = "success"
            confidence   = round(probability[1] * 100, 1)
            icon         = "🟢"
            advice       = "This wine has good chemical balance — suitable for serving."
        else:
            result       = "Poor Quality Wine"
            result_class = "danger"
            confidence   = round(probability[0] * 100, 1)
            icon         = "🔴"
            advice       = "This wine has poor chemical composition — not recommended for serving."

        return render_template('index.html',
            prediction_text=result,
            result_class=result_class,
            confidence=confidence,
            icon=icon,
            advice=advice,
            submitted=True
        )

    except Exception as e:
        return render_template('index.html',
            prediction_text=f"Error: {str(e)}",
            result_class="warning",
            submitted=True
        )

if __name__ == "__main__":
    app.run(debug=True)
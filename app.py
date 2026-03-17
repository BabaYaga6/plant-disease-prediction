from flask import Flask, render_template, request, redirect
import os

# ✅ CREATE APP FIRST
app = Flask(__name__)

# Folder to store uploaded images
UPLOAD_FOLDER = 'static'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


# Dummy model function
def model_predict(image_path):
    return "Apple___Black_rot"


# Home route
@app.route('/')
def home():
    return render_template('index.html')


# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']

    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        prediction = model_predict(filepath)

        if prediction == "Apple___Black_rot":
            prevention = "Apply fungicides, remove infected leaves"
            cause = "Fungal infection"
            accuracy = 92
        else:
            prevention = "General care"
            cause = "Unknown"
            accuracy = 75

        return render_template(
            'index.html',
            prediction=prediction,
            prevention=prevention,
            accuracy=accuracy,
            cause=cause,
            image_path=filepath
        )

    return redirect('/')


# Run app
if __name__ == '__main__':
    app.run(debug=True)
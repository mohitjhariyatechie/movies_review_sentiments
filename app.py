
from flask import Flask, request, render_template
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

# Initialize Flask app (capital F in Flask!)
app = Flask(__name__)

# Load IMDB word index
word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

# Load your trained model
model = load_model('model/simple_rnn_imdb.h5')

# Function to decode reviews
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

# Function to preprocess user input
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

# Function to make prediction
def predict_sentiment(review):
    preprocessed_input = preprocess_text(review)
    prediction = model.predict(preprocessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    return sentiment, prediction[0][0]

# Home route
@app.route('/')
def home():
    return render_template('home.html')

# Predict route
@app.route("/predict", methods=['POST'])
def predict():
    if request.method == 'POST':
        review_text = request.form['review_text']  # get input from form
        sentiment, score = predict_sentiment(review_text)  # call your function
        return render_template('home.html', 
                               review=review_text, 
                               sentiment=sentiment, 
                               score=round(float(score), 3))

if __name__ == "__main__":
    app.run(debug=True)

    




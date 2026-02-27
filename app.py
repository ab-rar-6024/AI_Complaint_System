from flask import Flask, request, render_template
import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load Dataset
data = pd.read_csv("complaints_dataset.csv")

# Encode Category
category_encoder = LabelEncoder()
data["category_encoded"] = category_encoder.fit_transform(data["category"])

# Encode Urgency
urgency_encoder = LabelEncoder()
data["urgency_encoded"] = urgency_encoder.fit_transform(data["urgency"])

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["complaint_text"])

# Train Category Model
category_model = LogisticRegression()
category_model.fit(X, data["category_encoded"])

# Train Urgency Model
urgency_model = LogisticRegression()
urgency_model.fit(X, data["urgency_encoded"])

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Custom Chennai locations list
chennai_locations = [
    "Anna Nagar", "T Nagar", "Velachery", "Tambaram",
    "Adyar", "Perambur", "Kodambakkam", "Nungambakkam",
    "Marina Beach", "OMR", "Guindy", "Saidapet",
    "Chromepet", "Porur", "Sholinganallur"
]

def extract_location(text):
    for location in chennai_locations:
        if location.lower() in text.lower():
            return location
    return "Not Detected"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    complaint = request.form["complaint"]

    # Vectorize input
    input_vector = vectorizer.transform([complaint])

    # Predict category
    category_pred = category_model.predict(input_vector)
    category = category_encoder.inverse_transform(category_pred)[0]

    # Predict urgency
    urgency_pred = urgency_model.predict(input_vector)
    urgency = urgency_encoder.inverse_transform(urgency_pred)[0]

    # Extract location
    location = extract_location(complaint)

    return render_template("index.html",
                           complaint=complaint,
                           category=category,
                           urgency=urgency,
                           location=location)

if __name__ == "__main__":
    app.run(debug=True)
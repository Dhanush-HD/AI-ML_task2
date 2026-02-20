import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("📩 AI Spam Message Classifier")

message = st.text_area("Enter a message")

if st.button("Predict"):
    message_vector = vectorizer.transform([message])
    prediction = model.predict(message_vector)

    if prediction[0] == 1:
        st.error("🚨 This is a Spam Message!")
    else:
        st.success("✅ This is Not Spam.")
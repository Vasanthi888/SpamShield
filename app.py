import streamlit as st
import joblib


# Load the trained model and TF-IDF vectorizer
model = joblib.load("model/spamshield_svm.pkl")
vectorizer = joblib.load("model/spamshield_tfidf.pkl")


# Page configuration
st.set_page_config(
    page_title="SpamShield",
    page_icon="🛡️",
    layout="centered"
)


# Title
st.title("🛡️ SpamShield")
st.subheader("SMS Spam Detection Using Machine Learning")

st.write(
    "Enter an SMS message below and SpamShield will predict "
    "whether it is Ham (legitimate) or Spam."
)


# SMS input
message = st.text_area(
    "Enter your SMS message:",
    height=150,
    placeholder="Example: Congratulations! You have won a free prize..."
)


# Prediction button
if st.button("🔍 Check Message"):

    if message.strip() == "":
        st.warning("Please enter an SMS message first.")

    else:
        # Convert the message into TF-IDF features
        message_tfidf = vectorizer.transform([message])

        # Predict using the final Linear SVM
        prediction = model.predict(message_tfidf)[0]

        # Display result
        if prediction == 1:
            st.error("🚨 SPAM MESSAGE")
            st.write("This message is likely to be spam.")

        else:
            st.success("✅ HAM MESSAGE")
            st.write("This message appears to be legitimate.")
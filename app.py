import streamlit as st
import joblib
import re

st.set_page_config(
    page_title="Email Spam & Phishing Detection",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Email Spam & Phishing Detection")
st.write(
    "This system combines **Machine Learning + Security Rules** "
    "to detect spam and sophisticated phishing emails."
)

@st.cache_resource
def load_model():
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text

PHISHING_KEYWORDS = [
    "randomly selected",
    "limited-time",
    "verify",
    "verification",
    "reply to this email",
    "eligible to receive",
    "claim your reward",
    "offer valid",
    "failure to respond",
    "forfeiture",
    "promotions department",
    "reward valued",
    "act now",
    "urgent"
]

def phishing_score(text):
    text = text.lower()
    score = 0
    for kw in PHISHING_KEYWORDS:
        if kw in text:
            score += 1
    return score

email_text = st.text_area(
    "✉️ Paste Email Content Here",
    height=260,
    placeholder="We are pleased to inform you that you have been selected..."
)

if st.button("🔍 Detect Spam / Phishing"):
    if email_text.strip() == "":
        st.warning("Please enter email content.")
    else:
        cleaned = clean_text(email_text)
        vector = vectorizer.transform([cleaned])

        spam_prob = model.predict_proba(vector)[0][1]
        rule_score = phishing_score(email_text)
        word_count = len(email_text.split())

        is_spam = False

        if spam_prob >= 0.45:
            is_spam = True
        if rule_score >= 2:
            is_spam = True
        if word_count > 120 and spam_prob >= 0.40:
            is_spam = True

        if is_spam:
            st.error(
                f"🚨 SPAM / PHISHING EMAIL\n\n"
                f"Spam Probability: {spam_prob:.2%}\n"
                f"Phishing Indicators Found: {rule_score}"
            )
        else:
            st.success(
                f"✅ NOT SPAM (HAM)\n\n"
                f"Confidence: {(1-spam_prob):.2%}"
            )

st.markdown("---")
st.caption("Machine Learning + Security Rules | Streamlit App")

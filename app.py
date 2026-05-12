from __future__ import annotations

import json
import re
from pathlib import Path

import bcrypt
import pandas as pd
import streamlit as st
import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer


BASE_DIR = Path(__file__).resolve().parent
USER_DATA_FILE = BASE_DIR / "user_data.json"
USERS_FOLDER = BASE_DIR / "users"
MODEL_DIR = BASE_DIR / "saved_model"

SENTIMENT_LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
EMAIL_PATTERN = re.compile(r"[^@]+@[^@]+\.[^@]+")


def initialize_storage() -> None:
    USERS_FOLDER.mkdir(exist_ok=True)
    if not USER_DATA_FILE.exists():
        USER_DATA_FILE.write_text("{}", encoding="utf-8")


def load_user_data() -> dict:
    initialize_storage()
    with USER_DATA_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_user_data(user_data: dict) -> None:
    with USER_DATA_FILE.open("w", encoding="utf-8") as file:
        json.dump(user_data, file, indent=2)


def is_valid_email(email: str) -> bool:
    return EMAIL_PATTERN.fullmatch(email) is not None


def is_valid_phone(phone: str) -> bool:
    normalized_phone = re.sub(r"\D", "", phone)
    return len(normalized_phone) == 10


def user_log_path(username: str) -> Path:
    return USERS_FOLDER / username / "logs.csv"


@st.cache_resource(show_spinner=False)
def load_model():
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
    return model, tokenizer


def sign_up(username: str, password: str, email: str, phone: str) -> bool:
    user_data = load_user_data()

    if username in user_data:
        st.error("Username already exists.")
        return False
    if len(username.strip()) < 3:
        st.error("Username must be at least 3 characters long.")
        return False
    if len(password) < 8:
        st.error("Password must be at least 8 characters long.")
        return False
    if not is_valid_email(email):
        st.error("Invalid email format.")
        return False
    if not is_valid_phone(phone):
        st.error("Phone number must contain 10 digits.")
        return False

    hashed_password = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    user_folder = USERS_FOLDER / username
    user_folder.mkdir(parents=True, exist_ok=True)

    user_data[username] = {
        "password": hashed_password,
        "email": email.strip(),
        "phone": re.sub(r"\D", "", phone),
        "log_file": str(user_log_path(username).relative_to(BASE_DIR)),
    }
    save_user_data(user_data)
    st.success("User registered successfully. Please sign in.")
    return True


def sign_in(username: str, password: str) -> bool:
    user_data = load_user_data()

    if username not in user_data:
        st.error("Username not found.")
        return False

    hashed_password = user_data[username]["password"]
    if bcrypt.checkpw(password.encode("utf-8"), hashed_password.encode("utf-8")):
        st.session_state["username"] = username
        st.session_state["logged_in"] = True
        st.success("Login successful!")
        return True

    st.error("Incorrect password.")
    return False


def logout() -> None:
    st.session_state["username"] = None
    st.session_state["logged_in"] = False
    st.rerun()


def log_task(task_type: str, input_text: str, output: str, confidence: float) -> None:
    username = st.session_state.get("username")
    if not username:
        return

    log_file = user_log_path(username)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    row = pd.DataFrame(
        [[task_type, input_text, output, round(confidence, 4)]],
        columns=["Task Type", "Input Text", "Output", "Confidence"],
    )

    if log_file.exists():
        row.to_csv(log_file, mode="a", header=False, index=False)
    else:
        row.to_csv(log_file, mode="w", header=True, index=False)


def load_recent_tasks(task_type: str, limit: int = 5) -> pd.DataFrame:
    username = st.session_state.get("username")
    if not username:
        return pd.DataFrame()

    log_file = user_log_path(username)
    if not log_file.exists():
        return pd.DataFrame()

    log_df = pd.read_csv(log_file)
    if log_df.empty:
        return log_df

    return log_df[log_df["Task Type"] == task_type].tail(limit)


def analyze_sentiment(text: str, model, tokenizer) -> tuple[str, float]:
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    probabilities = torch.softmax(logits, dim=-1)
    predicted_class_id = torch.argmax(logits, dim=-1).item()
    confidence = probabilities[0][predicted_class_id].item()
    return SENTIMENT_LABELS[predicted_class_id], confidence


def render_authentication() -> None:
    st.sidebar.title("User Authentication")
    auth_mode = st.sidebar.radio("Select Mode", ["Sign In", "Sign Up"])

    username = st.sidebar.text_input("Username")
    password = st.sidebar.text_input("Password", type="password")
    email = st.sidebar.text_input("Email") if auth_mode == "Sign Up" else ""
    phone = st.sidebar.text_input("Phone") if auth_mode == "Sign Up" else ""

    if auth_mode == "Sign Up":
        if st.sidebar.button("Create Account", use_container_width=True):
            if username and password and email and phone:
                sign_up(username, password, email, phone)
            else:
                st.sidebar.error("All fields are required.")
    else:
        if st.sidebar.button("Login", use_container_width=True):
            if username and password:
                sign_in(username, password)
            else:
                st.sidebar.error("Username and password are required.")


def render_dashboard() -> None:
    st.sidebar.write(f"Logged in as: `{st.session_state['username']}`")
    if st.sidebar.button("Logout", use_container_width=True):
        logout()

    st.title("Sentiment Analysis Dashboard")
    st.caption("Analyze free-form text with a fine-tuned DistilBERT classifier.")

    with st.expander("How it works", expanded=False):
        st.write(
            "Enter any sentence, review the predicted sentiment, and track your latest analyses in the history panel."
        )

    text_input = st.text_area(
        "Enter text",
        placeholder="Type or paste text to classify as positive, neutral, or negative...",
        height=160,
    )

    analyze_clicked = st.button("Analyze Sentiment", type="primary", use_container_width=True)
    if analyze_clicked:
        if not text_input.strip():
            st.warning("Please enter some text before running analysis.")
        else:
            model, tokenizer = load_model()
            with st.spinner("Analyzing sentiment..."):
                sentiment, confidence = analyze_sentiment(text_input, model, tokenizer)

            metric_col1, metric_col2 = st.columns(2)
            metric_col1.metric("Predicted Sentiment", sentiment)
            metric_col2.metric("Confidence", f"{confidence:.2%}")
            log_task("Sentiment Analysis", text_input.strip(), sentiment, confidence)

    recent_tasks = load_recent_tasks("Sentiment Analysis")
    st.subheader("Recent Analyses")
    if recent_tasks.empty:
        st.info("No recent activity yet. Run an analysis to build your history.")
    else:
        for _, row in recent_tasks.iloc[::-1].iterrows():
            with st.container(border=True):
                st.markdown(f"**Text**: {row['Input Text']}")
                st.markdown(f"**Prediction**: {row['Output']}")
                st.markdown(f"**Confidence**: {float(row['Confidence']):.2%}")


def main() -> None:
    st.set_page_config(
        page_title="Sentiment Analyzer",
        page_icon="💬",
        layout="centered",
    )
    initialize_storage()

    if "username" not in st.session_state:
        st.session_state["username"] = None
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False

    if not st.session_state["logged_in"]:
        st.title("Welcome to Sentiment Analyzer")
        st.caption("A Streamlit app for authenticated sentiment analysis with DistilBERT.")
        render_authentication()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()

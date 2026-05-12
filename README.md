# Sentiment Analysis Dashboard

A polished Streamlit application for text sentiment classification using a fine-tuned DistilBERT model. The project combines user authentication, per-user activity history, and a lightweight interface for predicting whether text is positive, neutral, or negative.

## Highlights

- DistilBERT-powered sentiment inference with confidence scores
- Streamlit dashboard with sign up and sign in flows
- Per-user analysis history stored as CSV logs
- Local model artifacts included for offline inference
- Training notebook included for experimentation and reproducibility

## Project Structure

```text
.
├── app.py                 # Main Streamlit application
├── ui2.py                 # Backward-compatible launcher
├── saved_model/           # Fine-tuned DistilBERT model + tokenizer artifacts
├── Training.ipynb         # Model training and experimentation notebook
├── youtube_dataset.csv    # Source dataset used during experimentation
└── requirements.txt       # Runtime dependencies
```

## Getting Started

### 1. Create an environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

Open the local Streamlit URL shown in your terminal and create an account to begin testing predictions.

## How It Works

1. Users register and sign in through the Streamlit sidebar.
2. The application loads a fine-tuned DistilBERT classification model from `saved_model/`.
3. Submitted text is tokenized and passed through the model.
4. The predicted label and confidence score are displayed in the dashboard.
5. Each authenticated user gets a local history of recent analyses.

## Notes

- Local user records and activity logs are intentionally excluded from version control.
- The included notebook and dataset make it easier to extend the model or retrain it on new data.
- For production deployment, you would typically replace file-based auth storage with a database and secrets management.

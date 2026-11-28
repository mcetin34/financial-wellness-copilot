# Fraud Detection & Financial Wellness Copilot

Track C Capstone Project | November 2026

An educational financial assistant integrating machine learning, deep learning, retrieval-augmented generation (RAG), tool calling, and a Streamlit interface. See [Türkçe kurulum ve metodoloji](README_TR.md).

## Project workflow

1. Explore 6,362,620 synthetic PaySim transactions, including 8,213 fraud labels.
2. Engineer balance, time and prior-recipient-frequency features; explore the data and statistical differences.
3. Compare Logistic Regression, Random Forest and XGBoost with a stratified 70/15/15 split, training-only preprocessing and class weights.
4. Evaluate an Autoencoder for anomaly detection.
5. Build a four-tool agent backed by a ChromaDB index of 666 document chunks and multilingual-e5-small embeddings.
6. Integrate model and agent into five Streamlit pages.

## Model performance

XGBoost was selected at a validation threshold of 0.96. Validation recall was 90.50% with 763 false positives. On the held-out test split, recall was 89.37%, precision was 58.69%, ROC-AUC was 0.99919, and the model flagged 1,101 of 1,232 fraud transactions with 775 false positives. The test recall fell slightly below the 90% target; the threshold remained fixed. Refer to the saved aggregate tables in `data/` and the methodological notes in README_TR.md.

## Run locally (Python 3.12)

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Set your own OpenRouter API key in the local `.env` file if you want live chat. The dashboard, direct Python tool tests and saved conversation examples work without an API key. Never commit credentials.

## Streamlit Community Cloud

- Select this repository and its main branch.
- Entry point: `app.py`.
- Advanced settings: Python 3.12.
- Optional Secrets (enter privately in the platform settings):

```toml
OPENROUTER_API_KEY = "YOUR_PRIVATE_KEY"
OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
```

Public visitors share the configured LLM quota; use a dedicated restricted key if enabling live chat. The first direct RAG query downloads the embedding model. Free providers can rate-limit requests, while direct tools and saved examples remain available.

## Artifacts and limitations

- `fraud_model.ubj` is the portable XGBoost model; `fraud_preprocessing.joblib` contains the original fitted transformations and decision threshold.
- `financal_db/` is the persistent ChromaDB index.
- `agent_evaluation.csv` and saved logs represent nine manual example scenarios before/after guardrail improvements, not general model accuracy.
- Demo customer data is synthetic; the UI is not real identity verification or banking integration. Transaction currency is unspecified, and a model flag is not proof of fraud.
- CFPB knowledge materials are US-oriented. They are not Turkish legal or regulatory guidance.
- FRED data was not merged because the simulation lacks compatible dates and geography.
- Source data: PaySim synthetic financial dataset; CFPB financial education publications. The original large dataset is not redistributed in this repository.

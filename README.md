# 🎯 CareerPath AI
Predicts placement chances (ML model) and gives personalised advice (LLM via Groq).

## Run locally
```bash
pip install -r backend/requirements.txt -r frontend/requirements.txt
python model/train.py
uvicorn backend.main:app --port 8000          # terminal 1
streamlit run frontend/app.py                 # terminal 2
```
## Run with Docker
```bash
cp .env.example .env   # then add your GROQ_API_KEY
docker compose up --build
```
## API
`GET /health` · `GET /model-info` · `POST /predict` · `POST /advice`. Interactive docs at `/docs`.

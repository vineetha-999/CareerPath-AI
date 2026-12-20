import os, json, time, logging
from contextlib import asynccontextmanager
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------- Config (from environment variables) ----------
MODEL_PATH = os.getenv("MODEL_PATH", "model/placement_model.joblib")
META_PATH = os.getenv("META_PATH", "model/metadata.json")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("careerpath")
STATE = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["model"] = joblib.load(MODEL_PATH)              # load ONCE at startup
    STATE["meta"] = json.load(open(META_PATH))
    log.info("Model %s v%s loaded", STATE["meta"]["name"], STATE["meta"]["version"])
    yield

app = FastAPI(title="CareerPath AI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.middleware("http")
async def log_requests(request: Request, call_next):     # ⏱️ log every request + latency
    start = time.time()
    response = await call_next(request)
    log.info("%s %s -> %s in %.0f ms", request.method, request.url.path, response.status_code, (time.time() - start) * 1000)
    return response

# ---------- Input / output shapes ----------
class Student(BaseModel):
    cgpa: float = Field(..., ge=0, le=10, description="CGPA out of 10")
    internships: int = Field(..., ge=0, le=20)
    projects: int = Field(..., ge=0, le=50)
    communication: float = Field(..., ge=0, le=10, description="Self-rated, 0-10")
    certifications: int = Field(..., ge=0, le=50)

class Prediction(BaseModel):
    placed: bool
    probability: float
    model_version: str

class AdviceRequest(Student):
    goal: str = Field("software engineer", description="The student's target role")

# ---------- Helpers ----------
def run_model(s: Student) -> Prediction:
    row = pd.DataFrame([s.model_dump()])[STATE["meta"]["features"]]
    prob = float(STATE["model"].predict_proba(row)[0, 1])
    return Prediction(placed=prob >= 0.5, probability=round(prob, 3), model_version=STATE["meta"]["version"])

def ask_llm(prompt: str) -> str:
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(503, "LLM not configured: set GROQ_API_KEY")
    from groq import Groq
    try:
        out = Groq().chat.completions.create(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}])
        return out.choices[0].message.content
    except Exception as e:
        log.error("LLM error: %s", e)
        raise HTTPException(503, "The AI advisor is busy. Please try again.")

# ---------- Routes ----------
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in STATE}

@app.get("/model-info")
def model_info():
    return STATE["meta"]

@app.post("/predict", response_model=Prediction)
def predict(student: Student):
    return run_model(student)

@app.post("/advice")
def advice(req: AdviceRequest):
    pred = run_model(req)                                   # 1. ML model
    prompt = (f"A student wants to become a {req.goal}. Profile: CGPA {req.cgpa}, {req.internships} internships, "
              f"{req.projects} projects, communication {req.communication}/10, {req.certifications} certifications. "
              f"Our ML model estimates a {pred.probability:.0%} placement chance. "
              "Give exactly 3 short, specific, encouraging action steps as a numbered list.")
    return {"prediction": pred, "advice": ask_llm(prompt)}   # 2. LLM, using the model's output

"""FastAPI service. Run from the project root:  uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs and try POST /predict."""
import torch
from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "models/distilbert-feedback"
app = FastAPI(title="Feedback Sentiment API")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)            # loaded ONCE at startup
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()

class PredictRequest(BaseModel):
    text: str
    @field_validator("text")
    @classmethod
    def not_empty(cls, v):
        if not v.strip():
            raise ValueError("text must not be empty")          # -> HTTP 422
        return v

class PredictResponse(BaseModel):
    label: str
    confidence: float

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    inputs = tokenizer(req.text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    i = int(probs.argmax())
    return PredictResponse(label=model.config.id2label[i], confidence=round(float(probs[i]), 4))

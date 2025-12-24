from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import torch
from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-small"

app = FastAPI(title="Embeddings API", version="1.0")
model = SentenceTransformer(MODEL_NAME)
model.eval()

class EmbedRequest(BaseModel):
    model: Optional[str] = MODEL_NAME
    texts: List[str]
    normalize: bool = True
    truncate: int = 512

class EmbedResponse(BaseModel):
    dim: int
    vectors: List[List[float]]

@app.get("/healthz")
def healthz():
    return {"ok": True, "model": MODEL_NAME}

@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    # defensive truncation (tokenizer also handles long texts)
    inputs = [(t or "")[:req.truncate] for t in req.texts]
    with torch.inference_mode():
        embs = model.encode(inputs, normalize_embeddings=req.normalize, convert_to_numpy=True)
    if isinstance(embs, np.ndarray):
        embs = embs.tolist()
    dim = len(embs[0]) if embs and embs[0] else 0
    return EmbedResponse(dim=dim, vectors=embs)

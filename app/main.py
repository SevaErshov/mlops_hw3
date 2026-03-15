import os
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

from app.model import RubertEmbedder
from app.model_onnx import RubertEmbedderONNX
from app.model_batching import RubertEmbedderBatching

app = FastAPI(title="Ershov HW3")

model_version = os.getenv("MODEL_VERSION", "pytorch")
if model_version == "pytorch":
    model = RubertEmbedder()
elif model_version == "onnx":
    model = RubertEmbedderONNX()
elif model_version == "onnx_batching":
    model = RubertEmbedderBatching()

class EmbedRequest(BaseModel):
    texts: List[str]


class EmbedResponse(BaseModel):
    embeddings: List[List[float]]


@app.on_event("startup")
def warmup():
    model.encode(["warmup"])
    print("Model warmup complete")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):

    embeddings = model.encode(req.texts)

    return {
        "embeddings": embeddings.tolist(),
    }


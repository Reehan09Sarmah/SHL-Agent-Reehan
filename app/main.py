import logging

from fastapi import FastAPI

logging.basicConfig(level=logging.INFO)

from app import agent
from app.schemas import ChatRequest, ChatResponse

app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):  # sync def: FastAPI runs it in a threadpool
    return agent.handle(req.messages)

"""FastAPI inference backend for the fine-tuned ticket-triage model.

Meant to run on a GPU box (RunPod). Loads the merged QLoRA adapter (folded
into the base weights, so no PEFT wrapper is needed at inference time -
same "merge before serving" lesson from the ticket-triage project itself:
merging cut latency to a third of the unmerged adapter's).

Usage:
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

import json
import re
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "swathikchhuggingface/ticket-triage-qwen2.5-1.5b-merged"

SYSTEM_PROMPT = (
    "You are an IT support ticket triage assistant. Given a ticket subject "
    "and description, classify it and respond with ONLY a JSON object with "
    "exactly these keys: \"category\" (one of: Network, Access/Password, "
    "Hardware, Software, Billing), \"priority\" (one of: P1-Critical, "
    "P2-High, P3-Medium, P4-Low), and \"severity_justification\" (one "
    "sentence explaining the priority based on business impact). "
    "No extra text, no markdown, just the JSON object."
)

model_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Loading {MODEL_ID}...")
    model_state["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_ID)
    model_state["model"] = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto",
    )
    model_state["model"].eval()
    print("Model loaded, ready to serve.")
    yield
    model_state.clear()


app = FastAPI(title="Ticket Triage Inference API", lifespan=lifespan)


class TicketRequest(BaseModel):
    subject: str
    description: str


class TicketResponse(BaseModel):
    category: str
    priority: str
    severity_justification: str
    latency_ms: float


def parse_prediction(raw_text: str):
    text = raw_text.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in model_state}


@app.post("/predict", response_model=TicketResponse)
def predict(ticket: TicketRequest):
    import time

    tokenizer = model_state["tokenizer"]
    model = model_state["model"]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Subject: {ticket.subject}\n\nDescription: {ticket.description}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]

    start = time.perf_counter()
    output_ids = model.generate(
        **inputs, max_new_tokens=120, do_sample=False, pad_token_id=tokenizer.pad_token_id,
    )
    latency_ms = (time.perf_counter() - start) * 1000

    raw = tokenizer.decode(output_ids[0][prompt_tokens:], skip_special_tokens=True)
    parsed = parse_prediction(raw)

    if parsed is None:
        raise HTTPException(status_code=502, detail=f"Model output wasn't valid JSON: {raw[:200]}")

    return TicketResponse(
        category=parsed.get("category", "unknown"),
        priority=parsed.get("priority", "unknown"),
        severity_justification=parsed.get("severity_justification", ""),
        latency_ms=latency_ms,
    )

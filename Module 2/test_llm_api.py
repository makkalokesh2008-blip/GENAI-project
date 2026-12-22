import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from test_llm_decoder import generate_text as  decoder_gt
from test_llm_encoder_decoder import generate_text as encoder_decoder_gt

app = FastAPI()

class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1)
    temperature: float = Field(default=0.7)
    top_k: int = Field(default=10)
    top_p: float = Field(default=0.9)

@app.post("/decoder/generate")
def decoder_generate(request: GenerationRequest):
    return {
        "prompt": request.prompt,
        "output": decoder_gt(
            request.prompt,
            request.temperature,
            request.top_k,
            request.top_p
        )
    }

@app.post("/encoder-decoder/generate")
def encoder_decoder_generate(request: GenerationRequest):
    return {
        "prompt": request.prompt,
        "output": encoder_decoder_gt(
            request.prompt,
            request.temperature,
            request.top_k,
            request.top_p
        )
    }
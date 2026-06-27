from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from moa.pipeline import run_async

load_dotenv()

app = FastAPI(title="LLM Mixture of Agents")


class QueryRequest(BaseModel):
    prompt: str


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.post("/query")
async def query(request: QueryRequest):
    proposals, synthesis = await run_async(request.prompt)
    return {
        "proposers": [
            {
                "model": p["model"],
                "model_short": p["model"].split("/")[-1],
                "response": p["response"],
                "error": p["error"],
            }
            for p in proposals
        ],
        "synthesis": synthesis["text"],
        "consensus_score": synthesis["consensus_score"],
        "score_rationale": synthesis["score_rationale"],
    }


app.mount("/static", StaticFiles(directory="static"), name="static")

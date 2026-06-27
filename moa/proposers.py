import asyncio
import os
from openai import AsyncOpenAI
from .config import (
    PROPOSER_MODELS, OPENROUTER_BASE_URL,
    GEMINI_MODEL, GEMINI_BASE_URL, GEMINI_MAX_TOKENS,
    PROPOSER_MAX_TOKENS, REQUEST_TIMEOUT,
)


async def _call_model(client: AsyncOpenAI, model: str, prompt: str, max_tokens: int = PROPOSER_MAX_TOKENS) -> dict:
    try:
        response = await asyncio.wait_for(
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            ),
            timeout=REQUEST_TIMEOUT,
        )
        return {"model": model, "response": response.choices[0].message.content, "error": None}
    except Exception as e:
        return {"model": model, "response": None, "error": str(e)}


async def gather_proposals(prompt: str) -> list[dict]:
    openrouter = AsyncOpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=OPENROUTER_BASE_URL,
    )
    gemini = AsyncOpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url=GEMINI_BASE_URL,
    )

    tasks = [_call_model(openrouter, model, prompt) for model in PROPOSER_MODELS]
    tasks.append(_call_model(gemini, GEMINI_MODEL, prompt, max_tokens=GEMINI_MAX_TOKENS))

    return await asyncio.gather(*tasks)

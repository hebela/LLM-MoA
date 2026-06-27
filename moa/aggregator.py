import os
import re
import anthropic
from .config import AGGREGATOR_MODEL, AGGREGATOR_MAX_TOKENS


_SYSTEM_PROMPT = """\
You are a synthesis engine in a Mixture-of-Agents system. You receive responses \
from multiple large language models answering the same user question.

Your task:
1. Identify points of agreement across the models — these form the high-confidence \
core of the answer.
2. Flag meaningful disagreements: where models diverge, note which models said what \
and why the disagreement matters.
3. Synthesize a final answer that reflects consensus confidence. Where there is strong \
agreement, state that clearly. Where models disagreed, acknowledge it and explain your \
resolution or leave the uncertainty explicit.

Format your response exactly as:
## Synthesis
<your final answer>

## Agreement & Dissent
<concise notes on where models agreed and where they diverged, naming models by their short ID>

## Consensus Score
SCORE: N/5
RATIONALE: <one sentence explaining the score>

Where N is an integer 1–5:
  1 = strong disagreement across models
  2 = more disagreement than agreement
  3 = mixed — some agreement, some meaningful divergence
  4 = broad agreement with minor differences
  5 = full consensus, no meaningful disagreement

Base the score only on models that returned substantive responses — ignore errors.\
"""


def _build_user_message(prompt: str, proposals: list[dict]) -> str:
    lines = [f"User question: {prompt}\n"]
    for p in proposals:
        model_short = p["model"].split("/")[-1]
        if p["error"]:
            lines.append(f"### {model_short}\n[ERROR: {p['error']}]\n")
        else:
            lines.append(f"### {model_short}\n{p['response']}\n")
    return "\n".join(lines)


def _parse_aggregation(text: str) -> dict:
    score_match = re.search(r'SCORE:\s*(\d)/5', text)
    rationale_match = re.search(r'RATIONALE:\s*(.+)', text)
    return {
        "text": text,
        "consensus_score": int(score_match.group(1)) if score_match else None,
        "score_rationale": rationale_match.group(1).strip() if rationale_match else None,
    }


def aggregate(prompt: str, proposals: list[dict]) -> dict:
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    message = client.messages.create(
        model=AGGREGATOR_MODEL,
        max_tokens=AGGREGATOR_MAX_TOKENS,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _build_user_message(prompt, proposals)}],
    )
    return _parse_aggregation(message.content[0].text)

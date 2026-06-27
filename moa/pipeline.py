import asyncio
from .proposers import gather_proposals
from .aggregator import aggregate


def run(prompt: str) -> tuple[list[dict], dict]:
    proposals = asyncio.run(gather_proposals(prompt))
    synthesis = aggregate(prompt, proposals)
    return proposals, synthesis

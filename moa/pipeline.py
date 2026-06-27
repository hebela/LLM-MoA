import asyncio
from .proposers import gather_proposals
from .aggregator import aggregate


async def run_async(prompt: str) -> tuple[list[dict], dict]:
    proposals = await gather_proposals(prompt)
    synthesis = aggregate(prompt, proposals)
    return proposals, synthesis


def run(prompt: str) -> tuple[list[dict], dict]:
    return asyncio.run(run_async(prompt))

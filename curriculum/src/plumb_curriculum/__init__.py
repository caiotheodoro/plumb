"""plumb_curriculum: Ornith-1.5 curriculum engine for AIA pay-application review.

The proposer (Ornith-1.5) proposes a parameter vector — injection set,
difficulty, SOV shape, state — which plumb_forge renders into an oracle-gated
pay application. V*D*N reward (Ornith-1.5 blog) selects valid, frontier-difficulty,
novel tasks into a curriculum buffer for the object-level RLVR pipeline.
"""

from .buffer import BufferEntry, TaskBuffer
from .proposer import MockProposer, OllamaProposer, Proposal, Proposer, parse_proposal
from .reward import frontier_reward, novelty_reward, task_reward, validity_reward

__all__ = [
    "BufferEntry",
    "TaskBuffer",
    "MockProposer",
    "OllamaProposer",
    "Proposal",
    "Proposer",
    "parse_proposal",
    "frontier_reward",
    "novelty_reward",
    "task_reward",
    "validity_reward",
]

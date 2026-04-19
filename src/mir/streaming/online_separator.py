from __future__ import annotations
from collections import deque, Counter
from typing import Deque, Sequence
import math
import random


class OnlineSeparator:
    """
    Chunk-level online separator.

    update_chunk(chunk_tokens) -> returns "A" or "B"
    """

    def __init__(
        self,
        window_size: int = 20,
        stickiness: float = 0.8,
        beta: float = 0.5,
        vocab_size: int = 100000,
        seed: int = 0,
        init_noise: float = 1e-3,
    ):
        self.window_size = window_size
        self.stickiness = stickiness
        self.beta = beta
        self.vocab_size = vocab_size

        self.window: Deque[tuple[list[str], str]] = deque()

        self.countA = Counter()
        self.countB = Counter()

        self.totalA = 0.0
        self.totalB = 0.0

        self.pi_prev = 0.5
        self.last_pA = 0.5
        self.last_pB = 0.5

        self.rng = random.Random(seed)
        self.init_noise = float(init_noise)

    def _apply_chunk(self, chunk_tokens: Sequence[str], assignment: str, delta: float):
        target = self.countA if assignment == "A" else self.countB

        for token in chunk_tokens:
            target[token] += delta
            if target[token] <= 0:
                del target[token]

        if assignment == "A":
            self.totalA += delta * len(chunk_tokens)
        else:
            self.totalB += delta * len(chunk_tokens)

    def _chunk_log_likelihood(self, chunk_tokens: Sequence[str], count, total):
        denom = total + self.beta * self.vocab_size
        log_lik = 0.0

        for token in chunk_tokens:
            log_lik += math.log(count[token] + self.beta) - math.log(denom)

        return log_lik

    def update_chunk(self, chunk_tokens: Sequence[str]) -> str:
        chunk_tokens = list(map(str, chunk_tokens))

        if self.totalA == 0.0 and self.totalB == 0.0:
            self._apply_chunk(chunk_tokens, "A", +1.0)
            self.window.append((chunk_tokens, "A"))
            self.pi_prev = 1.0
            self.last_pA = 1.0
            self.last_pB = 0.0
            return "A"

        if self.totalB == 0.0:
            self._apply_chunk(chunk_tokens, "B", +1.0)
            self.window.append((chunk_tokens, "B"))
            self.pi_prev = 0.0
            self.last_pA = 0.0
            self.last_pB = 1.0
            return "B"

        priorA = (
            self.pi_prev * self.stickiness +
            (1.0 - self.pi_prev) * (1.0 - self.stickiness)
        )
        priorB = (
            self.pi_prev * (1.0 - self.stickiness) +
            (1.0 - self.pi_prev) * self.stickiness
        )

        log_pA = math.log(max(priorA, 1e-300)) + self._chunk_log_likelihood(
            chunk_tokens, self.countA, self.totalA
        )
        log_pB = math.log(max(priorB, 1e-300)) + self._chunk_log_likelihood(
            chunk_tokens, self.countB, self.totalB
        )

        assignment = "A" if log_pA >= log_pB else "B"

        self._apply_chunk(chunk_tokens, assignment, +1.0)
        self.window.append((chunk_tokens, assignment))

        if len(self.window) > self.window_size:
            old_chunk, old_assignment = self.window.popleft()
            self._apply_chunk(old_chunk, old_assignment, -1.0)

        max_log_p = max(log_pA, log_pB)
        pA = math.exp(log_pA - max_log_p)
        pB = math.exp(log_pB - max_log_p)
        norm = pA + pB

        if norm <= 0.0:
            self.pi_prev = 0.5
            self.last_pA = 0.5
            self.last_pB = 0.5
        else:
            self.pi_prev = pA / norm
            self.last_pA = pA / norm
            self.last_pB = pB / norm

        return assignment

    def update(self, token: str) -> str:
        return self.update_chunk([token])
from typing import List, Sequence
from collections import Counter, deque


def window_tokens_from_chunks(window_chunks: Sequence[Sequence[str]]):
    tokens = []
    for chunk in window_chunks:
        tokens.extend(chunk)
    return tokens


def build_queries_from_chunk_assignments(
    stream_chunks: Sequence[Sequence[str]],
    assignments: Sequence[str],
):
    query_A = []
    query_B = []

    for chunk, a in zip(stream_chunks, assignments):
        if a not in ("A", "B"):
            raise ValueError(f"Unexpected assignment label: {a!r}")

        if a == "A":
            query_A.extend(chunk)
        else:
            query_B.extend(chunk)

    return query_A, query_B



class SlidingDualQueryBuilder:
    def __init__(self, window_size: int):
        self.window_size = int(window_size)
        self._entries = deque()
        self._counts_A = Counter()
        self._counts_B = Counter()

    def _apply_chunk(self, chunk, pA, pB, delta):
        for token in chunk:
            self._counts_A[token] += delta * pA
            self._counts_B[token] += delta * pB

            if self._counts_A[token] <= 1e-12:
                self._counts_A.pop(token, None)
            if self._counts_B[token] <= 1e-12:
                self._counts_B.pop(token, None)

    def push(self, chunk, pA, pB):
        chunk = tuple(map(str, chunk))
        pA = float(pA)
        pB = float(pB)

        self._entries.append((chunk, pA, pB))
        self._apply_chunk(chunk, pA, pB, +1.0)

        if len(self._entries) > self.window_size:
            old_chunk, old_pA, old_pB = self._entries.popleft()
            self._apply_chunk(old_chunk, old_pA, old_pB, -1.0)

    def _materialize_query(self, counts):
        query = []
        for token, count in counts.items():
            repeats = int(count + 0.5)
            if repeats > 0:
                query.extend([token] * repeats)
        return query

    def get_queries(self):
        return self._materialize_query(self._counts_A), self._materialize_query(self._counts_B)

    def get_window_chunks(self):
        return [list(chunk) for chunk, _, _ in self._entries]



def build_queries_from_assignments(
    tokens: List[str],
    assignments: List[str],
):
    """
    Build ordered queries from separator assignments.
    """

    query_A = []
    query_B = []

    for t, a in zip(tokens, assignments):
        if a == "A":
            query_A.append(t)
        else:
            query_B.append(t)

    return query_A, query_B
def build_chunks(tokens, chunk_size):
    chunks = []
    i = 0
    while i + chunk_size <= len(tokens):
        chunks.append(tokens[i:i+chunk_size])
        i += chunk_size
    return chunks


def sample_fixed_component_chunks(
    tokens,
    num_chunks,
    chunk_size,
    rng,
):
    chunks = build_chunks(tokens, chunk_size)

    if len(chunks) == 0:
        raise ValueError("Empty chunk set")

    return [list(rng.choice(chunks)) for _ in range(num_chunks)]


def generate_stream_trial(
    *,
    docA_id,
    docB_id,
    docA_tokens,
    docB_tokens,
    T,
    p,
    seed,
    chunk_size=2,
    fixed_chunks_A=None,
    fixed_chunks_B=None,
):
    import random
    rng = random.Random(seed)

    num_A = int(T * p)
    num_B = T - num_A

    if fixed_chunks_A is None:
        fixed_chunks_A = sample_fixed_component_chunks(
            docA_tokens,
            num_A,
            chunk_size,
            rng,
        )

    if fixed_chunks_B is None:
        fixed_chunks_B = sample_fixed_component_chunks(
            docB_tokens,
            num_B,
            chunk_size,
            rng,
        )

    if len(fixed_chunks_A) != num_A or len(fixed_chunks_B) != num_B:
        raise ValueError("Fixed chunk count does not match T and p")

    labeled_chunks = (
        [("A", list(chunk)) for chunk in fixed_chunks_A] +
        [("B", list(chunk)) for chunk in fixed_chunks_B]
    )
    rng.shuffle(labeled_chunks)

    stream_chunks = [chunk for _, chunk in labeled_chunks]
    chunk_labels = [lab for lab, _ in labeled_chunks]

    stream_tokens = []
    gt_labels = []

    for lab, chunk in labeled_chunks:
        stream_tokens.extend(chunk)
        gt_labels.extend([lab] * len(chunk))

    return {
        "docA_id": docA_id,
        "docB_id": docB_id,
        "stream_chunks": stream_chunks,
        "chunk_labels": chunk_labels,
        "stream_tokens": stream_tokens,
        "gt_labels": gt_labels,
        "tokens_A": [tok for chunk in fixed_chunks_A for tok in chunk],
        "tokens_B": [tok for chunk in fixed_chunks_B for tok in chunk],
    }
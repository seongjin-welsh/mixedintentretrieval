import time
import matplotlib.pyplot as plt
from pathlib import Path
from mir.baselines.oracle_bruteforce import oracle_bruteforce_partition


def measure_runtime(
    backend,
    window_chunks,
    docA_id,
    docB_id,
    top_k,
):
    start = time.perf_counter()
    oracle_bruteforce_partition(
        backend,
        window_chunks,
        docA_id,
        docB_id,
        top_k,
    )
    end = time.perf_counter()
    return end - start


def runtime_scaling_experiment(
    backend,
    window_chunks,
    docA_id,
    docB_id,
    top_k,
    output_path="outputs/runtime_scaling.png",
):
    ns = [6, 8, 10, 12, 14]
    times = []

    for n in ns:
        subset = window_chunks[:n]
        t = measure_runtime(
            backend,
            subset,
            docA_id,
            docB_id,
            top_k,
        )
        times.append(t)

    plt.figure()
    plt.plot(ns, times, marker="o")
    plt.yscale("log")
    plt.xlabel("n (window size)")
    plt.ylabel("Runtime (log scale)")
    plt.title("Oracle brute-force runtime scaling")
    plt.grid(True)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()

    return ns, times
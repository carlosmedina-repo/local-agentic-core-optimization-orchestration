from __future__ import annotations

import argparse
import statistics
import time

import httpx
import psutil


def run_benchmark(base_url: str, session_id: str, prompt: str, rounds: int):
    proc = psutil.Process()
    peak_rss = 0
    ttfts = []
    tps_values = []

    with httpx.Client(base_url=base_url, timeout=180.0) as client:
        for idx in range(rounds):
            started = time.perf_counter()
            res = client.post(
                "/chat",
                json={
                    "session_id": session_id,
                    "user_message": f"[run {idx + 1}] {prompt}",
                    "interrupt_previous": True,
                },
            )
            elapsed = time.perf_counter() - started
            res.raise_for_status()
            payload = res.json()
            ttfts.append(payload["ttft_ms"])
            tps_values.append(payload["tokens_per_second"])

            rss = proc.memory_info().rss
            peak_rss = max(peak_rss, rss)

            print(
                f"run={idx + 1} wall={elapsed:.2f}s "
                f"ttft_ms={payload['ttft_ms']:.1f} "
                f"tps={payload['tokens_per_second']:.2f} "
                f"tokens={payload['total_tokens']} device={payload['device_used']}"
            )

    print("\n=== Aggregate ===")
    print(f"TTFT avg: {statistics.mean(ttfts):.2f} ms")
    print(f"Tokens/sec avg: {statistics.mean(tps_values):.2f}")
    print(f"Peak RSS: {peak_rss / (1024 ** 2):.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--session-id", default="bench-session")
    parser.add_argument(
        "--prompt",
        default="Plan a 3-step tool-calling strategy for triaging a failed CI run.",
    )
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    run_benchmark(args.base_url, args.session_id, args.prompt, args.rounds)

"""Load-test a running prediction service (used for the Kubernetes autoscaling demo).

    uv run python scripts/load_test.py                    # http://localhost:30096, 120 s, 8 workers
    uv run python scripts/load_test.py --url http://localhost:9696 --duration 30 --concurrency 4

Concurrent workers send POST /predict requests with real formulas until the time is up.
Progress is printed every 10 s; at the end: throughput, latency percentiles, errors, and
how many requests each pod served (from the X-Served-By response header).
Uses only the Python standard library.
"""

import argparse
import json
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

FORMULAS = [
    "YBa2Cu3O7",
    "HgBa2Ca2Cu3O8",
    "Bi2Sr2CaCu2O8",
    "La1.85Sr0.15CuO4",
    "Tl2Ba2Ca2Cu3O10",
    "MgB2",
    "Nb3Sn",
    "Nb3Ge",
    "NbTi",
    "Ba0.6K0.4Fe2As2",
    "LaFeAsO0.9F0.1",
    "FeSe",
    "Nb",
    "Pb",
    "V3Si",
    "Al",
]


class Stats:
    """Results shared by all workers."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latencies: list[float] = []
        self.errors: Counter[str] = Counter()
        self.pods: Counter[str] = Counter()

    def record(self, latency: float | None, pod: str | None, error: str | None) -> None:
        with self.lock:
            if error:
                self.errors[error] += 1
            else:
                self.latencies.append(latency)
                self.pods[pod or "unknown"] += 1


def worker(url: str, deadline: float, seed: int, stats: Stats) -> None:
    rng = random.Random(seed)
    while time.perf_counter() < deadline:
        request = urllib.request.Request(
            url,
            data=json.dumps({"formula": rng.choice(FORMULAS)}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                response.read()
                pod = response.headers.get("X-Served-By")
            stats.record(time.perf_counter() - started, pod, None)
        except urllib.error.HTTPError as error:
            stats.record(None, None, f"HTTP {error.code}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            stats.record(None, None, type(error).__name__)
            time.sleep(0.2)  # don't spin while the service is unreachable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:30096")
    parser.add_argument("--duration", type=int, default=120, help="seconds (default 120)")
    parser.add_argument("--concurrency", type=int, default=8, help="parallel workers (default 8)")
    args = parser.parse_args()

    endpoint = f"{args.url.rstrip('/')}/predict"
    print(f"Load test: {args.concurrency} workers -> POST {endpoint} for {args.duration} s")
    stats = Stats()
    started = time.perf_counter()
    deadline = started + args.duration

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for seed in range(args.concurrency):
            pool.submit(worker, endpoint, deadline, seed, stats)
        previous_done, previous_time = 0, started
        while (now := time.perf_counter()) < deadline:
            time.sleep(min(10.0, max(deadline - now, 0.0)))
            with stats.lock:
                done, failed = len(stats.latencies), sum(stats.errors.values())
                pods = len(stats.pods)
            now = time.perf_counter()
            rate = (done - previous_done) / (now - previous_time)
            print(
                f"  {now - started:5.0f} s  {done:7d} ok  {failed:5d} errors  "
                f"{rate:6.1f} req/s  {pods} pod(s) serving"
            )
            previous_done, previous_time = done, now

    elapsed = time.perf_counter() - started
    latencies = sorted(stats.latencies)
    total_errors = sum(stats.errors.values())
    print(f"\nRequests: {len(latencies)} ok, {total_errors} failed in {elapsed:.0f} s")
    if stats.errors:
        print("Errors:", ", ".join(f"{name} x{count}" for name, count in stats.errors.items()))
    if len(latencies) < 2:
        print("Not enough successful requests to report latency.", file=sys.stderr)
        return 1
    cuts = statistics.quantiles(latencies, n=100)
    print(f"Throughput: {len(latencies) / elapsed:.1f} requests/s")
    print(
        "Latency (ms): "
        f"p50 {1000 * cuts[49]:.0f}  p90 {1000 * cuts[89]:.0f}  "
        f"p99 {1000 * cuts[98]:.0f}  max {1000 * latencies[-1]:.0f}"
    )
    print("Requests per pod:")
    for pod, count in sorted(stats.pods.items()):
        print(f"  {pod:<45} {count:7d}  ({100 * count / len(latencies):.0f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Backend reliability study.
===========================
Run manually, after activating the venv (Ollama running, .env filled in):

    venv\\Scripts\\python reliability_test.py --session-label weekday-morning
    venv\\Scripts\\python reliability_test.py --report

Why this exists: the failover chain's cloud models were originally picked
from small live smoke tests (gemini-2.5-flash went 4/4 while
gemini-3.8-flash returned 503 on 4 of 6 calls; groq's gpt-oss-20b passed
3/3 test prompts - see the comments next to GEMINI_MODEL / GROQ_MODEL in
main.py). Six calls is enough to reject a model that is clearly broken, not
enough to say how reliable the survivors are. This script re-checks those
picks with a larger, logged sample, against the rejected alternatives too,
so the comparison can actually come out either way.

Design choices, each on purpose:

- Calls go through backends.py's real Backend classes with the SAME
  timeouts main.py uses (120s / 60s / 30s), so "failed" here means exactly
  what it means in the failover chain: this call would have fallen through
  to the next tier.
- Candidates are interleaved in rounds (call 1 to every candidate, then
  call 2 to every candidate, ...) rather than 50 calls to one model then 50
  to the next, and the order within each round is shuffled. A provider
  having a bad ten minutes then hits every candidate roughly equally,
  and no candidate is always called first or always right after its
  rival - the same reason you randomize treatment order in an experiment.
- One run is one "session" (default 10 calls per candidate). The intended
  protocol is 5 sessions at different times of day / days of the week, for
  ~50 calls per candidate - provider outages and rate limiting are bursty
  and time-dependent, so 50 calls in one sitting would mostly measure one
  moment.
- Every call (success or failure) is appended to runs/reliability.db -
  nothing is aggregated in memory only, so a killed session keeps
  everything it already did (unlike generate_eval_set.py - see README's
  Known Limitations).
- Failures are classified (timeout / connect_error / http_429 / http_5xx /
  http_4xx / bad_response / missing_key / other), not just counted - a 429
  (our own free-tier quota) and a 503 (the provider is overloaded) mean
  different things for a failover tier.
- --report gives each candidate's success rate with a Wilson 95% confidence
  interval, not just a percentage: 50/50 successes is a lower bound of
  ~92.9%, not "100% reliable", and the interval is what makes two
  candidates' numbers honestly comparable at this sample size.
- The Wilson interval assumes independent calls, and provider failures
  are bursty (an outage fails several calls in a row), so pooled calls
  overstate certainty somewhat. The report therefore also shows the
  per-session success range (worst and best session): if those differ a
  lot, trust the pooled interval less.
- An attempt interrupted before its result is recorded (Ctrl+C, a killed
  process) is deliberately not logged: it says nothing about the provider.
- Run sessions one at a time. Two overlapping sessions double the request
  rate against the same free-tier quota and would log our own 429s as
  provider failures.
"""

import argparse
import asyncio
import json
import math
import os
import random
import sqlite3
import statistics
import time
import uuid
from datetime import datetime, timezone

import httpx
from dotenv import load_dotenv

from backends import Backend, GeminiBackend, GroqBackend, OllamaBackend

load_dotenv()

# Same values as main.py (not imported from it: importing main.py loads the
# sentence-transformer model, ~20s, which this script never uses). If
# main.py's timeouts change, change these too - the point is that a
# "failure" here is a call that would have failed over there.
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT_SECONDS = 120.0
GEMINI_TIMEOUT_SECONDS = 60.0
GROQ_TIMEOUT_SECONDS = 30.0

RESULTS_DB_PATH = os.path.join("runs", "reliability.db")
ERROR_MESSAGE_CHARS = 300

# Short, varied, cheap prompts. Reliability is the question here, not
# answer quality, so keeping generations short keeps CPU time and cloud
# quota spent per call low.
PROMPTS = [
    "What is the capital of Japan?",
    "Name three primary colors.",
    "What is 12 times 7?",
    "Give one synonym for 'happy'.",
    "What gas do plants absorb from the air?",
    "Who wrote 'Romeo and Juliet'?",
    "What is the boiling point of water in Celsius?",
    "Translate 'thank you' into Spanish.",
    "What is the largest planet in the solar system?",
    "Name a prime number between 10 and 20.",
]

# (tier, chosen_in_main_py, backend factory). Chosen models are the ones
# main.py actually uses; the others are the alternatives they were picked
# over, so the study can confirm or overturn the original choice.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")


def build_candidates(skip_ollama: bool) -> list[tuple[str, bool, Backend]]:
    candidates: list[tuple[str, bool, Backend]] = []
    if not skip_ollama:
        candidates += [
            ("ollama", True, OllamaBackend("qwen2.5:1.5b", OLLAMA_URL, OLLAMA_TIMEOUT_SECONDS)),
            ("ollama", True, OllamaBackend("qwen2.5:3b", OLLAMA_URL, OLLAMA_TIMEOUT_SECONDS)),
        ]
    # gemini-2.5-flash (main.py's GEMINI_MODEL when this study began) was
    # dropped after session 1: all 10 calls returned 404 "no longer
    # available to new users" - Google retired it, though it still appears
    # in /v1beta/models. Its session-1 rows stay in the results db. These
    # are the live text Flash models its replacement is chosen from.
    # gemini-flash-latest is a moving alias: measured for comparison, but a
    # pinned versioned name is preferred so the gateway's behavior can't
    # change underneath it.
    candidates += [
        ("gemini", False, GeminiBackend(model, GEMINI_API_KEY, GEMINI_TIMEOUT_SECONDS))
        for model in (
            "gemini-3.5-flash",
            "gemini-3.6-flash",
            "gemini-3.7-flash",
            "gemini-3.8-flash",
            "gemini-flash-latest",
        )
    ]
    candidates += [
        ("groq", True, GroqBackend("openai/gpt-oss-20b", GROQ_API_KEY, GROQ_TIMEOUT_SECONDS)),
        ("groq", False, GroqBackend("openai/gpt-oss-120b", GROQ_API_KEY, GROQ_TIMEOUT_SECONDS)),
    ]
    return candidates


def classify_error(exc: BaseException) -> tuple[str, int | None]:
    """Map an exception out of Backend.generate() to (error_class, http_status)."""
    if isinstance(exc, httpx.TimeoutException):
        return "timeout", None
    if isinstance(exc, httpx.ConnectError):
        return "connect_error", None
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 429:
            return "http_429", status
        if status >= 500:
            return "http_5xx", status
        return "http_4xx", status
    if isinstance(exc, (KeyError, IndexError, TypeError, json.JSONDecodeError)):
        # A 200 whose body wasn't valid JSON or didn't have the expected
        # shape - e.g. a Gemini reply with no text part (a safety block
        # looks like this).
        return "bad_response", None
    if isinstance(exc, RuntimeError) and "API_KEY is not set" in str(exc):
        return "missing_key", None
    return "other", None


def init_results_db(path: str = RESULTS_DB_PATH) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                run_id TEXT NOT NULL,
                session_label TEXT NOT NULL,
                tier TEXT NOT NULL,
                model TEXT NOT NULL,
                chosen INTEGER NOT NULL,
                prompt_index INTEGER NOT NULL,
                success INTEGER NOT NULL,
                error_class TEXT,
                http_status INTEGER,
                latency_ms REAL NOT NULL,
                error_message TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def log_call(row: dict, path: str = RESULTS_DB_PATH) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """
            INSERT INTO calls (timestamp, run_id, session_label, tier, model, chosen,
                               prompt_index, success, error_class, http_status,
                               latency_ms, error_message)
            VALUES (:timestamp, :run_id, :session_label, :tier, :model, :chosen,
                    :prompt_index, :success, :error_class, :http_status,
                    :latency_ms, :error_message)
            """,
            row,
        )
        conn.commit()
    finally:
        conn.close()


async def one_call(backend: Backend, prompt: str) -> tuple[bool, str | None, int | None, float, str | None]:
    start = time.perf_counter()
    try:
        await backend.generate(prompt)
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        error_class, status = classify_error(exc)
        # httpx error messages include the request URL, never the API key
        # (keys are sent as headers - see backends.py), so this is safe to
        # store and commit.
        message = f"{type(exc).__name__}: {exc}"[:ERROR_MESSAGE_CHARS]
        return False, error_class, status, latency_ms, message
    latency_ms = (time.perf_counter() - start) * 1000
    return True, None, None, latency_ms, None


async def run_session(session_label: str, calls: int, cloud_interval: float, skip_ollama: bool) -> None:
    missing = [name for name, key in (("GEMINI_API_KEY", GEMINI_API_KEY), ("GROQ_API_KEY", GROQ_API_KEY)) if not key]
    if missing:
        # Refuse to start rather than log a session of "missing_key"
        # failures - that would measure our setup, not the providers.
        raise SystemExit(f"{', '.join(missing)} not set in .env - see .env.example. Nothing was run or logged.")
    init_results_db()
    candidates = build_candidates(skip_ollama)
    # One id per invocation, so two runs that reuse a label still count as
    # two sessions in the report.
    run_id = uuid.uuid4().hex
    rng = random.Random(run_id)
    total = calls * len(candidates)
    print(f"Session '{session_label}' (run {run_id[:8]}): {calls} calls x {len(candidates)} candidates = {total} calls")
    print(f"Results append to {RESULTS_DB_PATH}\n")

    done = 0
    try:
        for i in range(calls):
            prompt_index = i % len(PROMPTS)
            round_order = list(candidates)
            rng.shuffle(round_order)
            for tier, chosen, backend in round_order:
                ok, error_class, status, latency_ms, message = await one_call(backend, PROMPTS[prompt_index])
                done += 1
                log_call({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "run_id": run_id,
                    "session_label": session_label,
                    "tier": tier,
                    "model": backend.model,
                    "chosen": int(chosen),
                    "prompt_index": prompt_index,
                    "success": int(ok),
                    "error_class": error_class,
                    "http_status": status,
                    "latency_ms": latency_ms,
                    "error_message": message,
                })
                outcome = "ok  " if ok else f"FAIL {error_class}"
                print(f"[{done:>3}/{total}] {backend.model:<22} {outcome:<20} {latency_ms:>10.1f} ms")
                # Cloud free tiers have per-minute request quotas; spacing
                # calls out keeps us measuring the provider, not our own
                # quota. Local Ollama calls need no spacing.
                if tier != "ollama":
                    await asyncio.sleep(cloud_interval)
    finally:
        for _, _, backend in candidates:
            await backend.aclose()


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion. Better than the
    plain p +/- z*sqrt(p(1-p)/n) at small n and near 0% or 100%, which is
    exactly where these numbers live."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def report(path: str = RESULTS_DB_PATH) -> None:
    if not os.path.exists(path):
        print(f"No results yet at {path} - run a session first.")
        return
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT tier, model, chosen, success, error_class, latency_ms, run_id FROM calls"
        ).fetchall()
    finally:
        conn.close()

    by_model: dict[tuple[str, str, int], list[tuple]] = {}
    for tier, model, chosen, success, error_class, latency_ms, run_id in rows:
        by_model.setdefault((tier, model, chosen), []).append((success, error_class, latency_ms, run_id))

    width = 128
    print("=" * width)
    print("BACKEND RELIABILITY (all sessions in runs/reliability.db)")
    print("=" * width)
    print(f"{'tier':<7} {'model':<22} {'chosen':<7} {'n':>4} {'sessions':>8} {'success':>8} "
          f"{'95% CI (Wilson)':>17} {'per-session':>15} {'p50 ms':>9} {'p95 ms':>9}  failures")
    print("-" * width)
    for (tier, model, chosen), calls in sorted(by_model.items()):
        n = len(calls)
        successes = sum(c[0] for c in calls)
        low, high = wilson_interval(successes, n)
        ok_latencies = [c[2] for c in calls if c[0]]
        sessions = len({c[3] for c in calls})
        per_session: dict[str, list[int]] = {}
        for c in calls:
            per_session.setdefault(c[3], []).append(c[0])
        session_rates = [sum(v) / len(v) for v in per_session.values()]
        session_range = f"{min(session_rates):.0%}-{max(session_rates):.0%}"
        failures: dict[str, int] = {}
        for c in calls:
            if not c[0]:
                failures[c[1]] = failures.get(c[1], 0) + 1
        failure_text = ", ".join(f"{k}={v}" for k, v in sorted(failures.items())) or "-"
        print(f"{tier:<7} {model:<22} {'yes' if chosen else 'no':<7} {n:>4} {sessions:>8} "
              f"{successes / n:>8.1%} {f'{low:.1%}-{high:.1%}':>17} {session_range:>15} "
              f"{percentile(ok_latencies, 50):>9.0f} {percentile(ok_latencies, 95):>9.0f}  {failure_text}")
    print("=" * width)
    print("Success = generate() returned within main.py's timeout for that tier (i.e. would NOT have failed over).")
    print("p50/p95 are over successful calls only. With n~50, p95 is roughly the 3rd-slowest call - treat it as rough.")
    print("Wilson assumes independent calls; failures are bursty, so if the per-session range is wide, trust the CI less.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--session-label", help="e.g. 'sat-morning' - label this run; required unless --report")
    parser.add_argument("--calls", type=int, default=10, help="calls per candidate in this session (default 10)")
    parser.add_argument("--cloud-interval", type=float, default=5.0,
                        help="seconds to wait after each cloud call, to stay under free-tier quotas (default 5)")
    parser.add_argument("--skip-ollama", action="store_true",
                        help="cloud candidates only (Ollama calls on CPU are the slow part of a session)")
    parser.add_argument("--report", action="store_true", help="print the summary table and exit")
    args = parser.parse_args()

    if args.report:
        report()
        return
    if not args.session_label:
        parser.error("--session-label is required for a run (or pass --report)")
    asyncio.run(run_session(args.session_label, args.calls, args.cloud_interval, args.skip_ollama))
    print()
    report()


if __name__ == "__main__":
    main()

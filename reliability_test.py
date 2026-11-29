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
- Each attempt is written as "pending" before it is sent and updated with
  its outcome after, so an attempt cut off by Ctrl+C or a killed process
  is still on record ("pending"/"interrupted"). Those rows are excluded
  from success rates (they say nothing about the provider) and counted
  separately in the report.
- Only one session can run at a time (an OS file lock on
  runs/reliability.lock). Two overlapping sessions would double the
  request rate against the same free-tier quota and log our own 429s as
  provider failures.
- Models and timeouts come from config.py, the same module main.py uses,
  so the study can't drift from what the gateway actually runs.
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
# The exact models and timeouts the gateway runs with, shared with main.py
# via config.py rather than copied, so a "failure" here is always a call
# that would have failed over there, and the production models are always
# among the candidates (see build_candidates()).
from config import (
    GEMINI_MODEL,
    GEMINI_TIMEOUT_SECONDS,
    GROQ_MODEL,
    GROQ_TIMEOUT_SECONDS,
    OLLAMA_TIMEOUT_SECONDS,
    OLLAMA_URL,
)

load_dotenv()

RESULTS_DB_PATH = os.path.join("runs", "reliability.db")
LOCK_PATH = os.path.join("runs", "reliability.lock")
# Rows written before a call is sent, then updated with its outcome. A row
# still "pending" or marked "interrupted" was cut off by Ctrl+C or a killed
# process: it is kept as a record of the attempt but excluded from success
# rates, since it says nothing about the provider.
PENDING = "pending"
INTERRUPTED = "interrupted"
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

# chosen = the model config.py currently points the gateway at. The others
# are alternatives, so the study can confirm or overturn that choice.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")


def build_candidates(skip_ollama: bool) -> list[tuple[str, bool, Backend]]:
    candidates: list[tuple[str, bool, Backend]] = []
    if not skip_ollama:
        candidates += [
            ("ollama", True, OllamaBackend("qwen2.5:1.5b", OLLAMA_URL, OLLAMA_TIMEOUT_SECONDS)),
            ("ollama", True, OllamaBackend("qwen2.5:3b", OLLAMA_URL, OLLAMA_TIMEOUT_SECONDS)),
        ]
    # Gemini alternatives: the live text Flash models. Session 1 found
    # gemini-2.5-flash (config.py's GEMINI_MODEL) retired for new users -
    # 10/10 calls returned 404 while it was still listed in /v1beta/models -
    # and its replacement is chosen from these. gemini-flash-latest is a
    # moving alias: measured for comparison, but a pinned versioned name is
    # preferred so the gateway's behavior can't change underneath it.
    gemini_models = [
        "gemini-3.5-flash",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-flash-latest",
    ]
    groq_models = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    # The production model is always measured, whatever config.py says, so
    # the study can't silently stop covering what the gateway really calls.
    if GEMINI_MODEL not in gemini_models:
        gemini_models.insert(0, GEMINI_MODEL)
    if GROQ_MODEL not in groq_models:
        groq_models.insert(0, GROQ_MODEL)
    candidates += [
        ("gemini", model == GEMINI_MODEL, GeminiBackend(model, GEMINI_API_KEY, GEMINI_TIMEOUT_SECONDS))
        for model in gemini_models
    ]
    candidates += [
        ("groq", model == GROQ_MODEL, GroqBackend(model, GROQ_API_KEY, GROQ_TIMEOUT_SECONDS))
        for model in groq_models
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


def start_call(row: dict, path: str = RESULTS_DB_PATH) -> int:
    """Record an attempt BEFORE it is sent, as pending. Returns its row id.
    If the process dies mid-call, the row stays pending: the attempt is on
    record, but report() leaves it out of every success rate."""
    conn = sqlite3.connect(path)
    try:
        cur = conn.execute(
            """
            INSERT INTO calls (timestamp, run_id, session_label, tier, model, chosen,
                               prompt_index, success, error_class, http_status,
                               latency_ms, error_message)
            VALUES (:timestamp, :run_id, :session_label, :tier, :model, :chosen,
                    :prompt_index, 0, :pending, NULL, 0, NULL)
            """,
            {**row, "pending": PENDING},
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def finish_call(row_id: int, outcome: dict, path: str = RESULTS_DB_PATH) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """
            UPDATE calls SET success = :success, error_class = :error_class,
                             http_status = :http_status, latency_ms = :latency_ms,
                             error_message = :error_message
            WHERE id = :id
            """,
            {**outcome, "id": row_id},
        )
        conn.commit()
    finally:
        conn.close()


class SessionLock:
    """Only one study session at a time. Two overlapping sessions would
    double the request rate against the same free-tier quotas and log our
    own 429s as provider failures. Uses an OS file lock (fcntl on
    Mac/Linux, msvcrt on Windows), which the OS releases if the process
    dies - so a crashed session never leaves a stale lock behind."""

    def __init__(self, path: str = LOCK_PATH):
        self.path = path
        self._file = None

    def __enter__(self) -> "SessionLock":
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._file = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt

                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._file.close()
            raise SystemExit(
                "Another reliability session is already running (runs/reliability.lock is held). "
                "Run sessions one at a time. Nothing was run or logged."
            )
        return self

    def __exit__(self, *exc) -> None:
        if os.name == "nt":
            import msvcrt

            self._file.seek(0)
            msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
        self._file.close()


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
    with SessionLock():
        await _run_locked(session_label, calls, cloud_interval, skip_ollama)


async def _run_locked(session_label: str, calls: int, cloud_interval: float, skip_ollama: bool) -> None:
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
                row_id = start_call({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "run_id": run_id,
                    "session_label": session_label,
                    "tier": tier,
                    "model": backend.model,
                    "chosen": int(chosen),
                    "prompt_index": prompt_index,
                })
                try:
                    ok, error_class, status, latency_ms, message = await one_call(backend, PROMPTS[prompt_index])
                except BaseException:
                    # Ctrl+C / cancellation mid-call: mark the attempt as
                    # interrupted (excluded from success rates), then stop.
                    finish_call(row_id, {
                        "success": 0, "error_class": INTERRUPTED, "http_status": None,
                        "latency_ms": 0, "error_message": None,
                    })
                    raise
                done += 1
                finish_call(row_id, {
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


def _is_current_pick(tier: str, model: str) -> bool:
    # "chosen" in the table means "what config.py uses now". The per-row
    # chosen flag records what config said at the time of each call, which
    # changes when GEMINI_MODEL is switched - grouping by it split one
    # model across two rows (gemini-3.5-flash did exactly that).
    if tier == "gemini":
        return model == GEMINI_MODEL
    if tier == "groq":
        return model == GROQ_MODEL
    return True  # both local Ollama models are used (the router picks one)


def report(path: str = RESULTS_DB_PATH, exclude_sessions: tuple[str, ...] = ()) -> None:
    if not os.path.exists(path):
        print(f"No results yet at {path} - run a session first.")
        return
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT tier, model, session_label, success, error_class, latency_ms, run_id FROM calls"
            " WHERE error_class IS NULL OR error_class NOT IN (?, ?)",
            (PENDING, INTERRUPTED),
        ).fetchall()
        # A session can be excluded by its label or by its unique run_id
        # (labels are free text and could be reused across runs).
        rows = [r for r in rows if r[2] not in exclude_sessions and r[6] not in exclude_sessions]
        cut_off = sum(
            1
            for label, run_id in conn.execute(
                "SELECT session_label, run_id FROM calls WHERE error_class IN (?, ?)",
                (PENDING, INTERRUPTED),
            )
            if label not in exclude_sessions and run_id not in exclude_sessions
        )
    finally:
        conn.close()

    by_model: dict[tuple[str, str], list[tuple]] = {}
    for tier, model, _label, success, error_class, latency_ms, run_id in rows:
        by_model.setdefault((tier, model), []).append((success, error_class, latency_ms, run_id))

    width = 128
    print("=" * width)
    scope = f"excluding session(s): {', '.join(exclude_sessions)}" if exclude_sessions else "all sessions"
    print(f"BACKEND RELIABILITY ({scope} in runs/reliability.db)")
    print("=" * width)
    print(f"{'tier':<7} {'model':<22} {'in use':<7} {'n':>4} {'sessions':>8} {'success':>8} "
          f"{'95% CI (Wilson)':>17} {'per-session':>15} {'p50 ms':>9} {'p95 ms':>9}  failures")
    print("-" * width)
    for (tier, model), calls in sorted(by_model.items()):
        chosen = _is_current_pick(tier, model)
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
    if cut_off:
        print(f"{cut_off} attempt(s) were cut off by an interrupted session and are excluded above.")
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
    parser.add_argument("--exclude-session", action="append", default=[], metavar="LABEL_OR_RUN_ID",
                        help="leave a session out of the report (repeatable; a session label, or a "
                             "run_id if a label was reused), e.g. one that only measured our own "
                             "exhausted quota")
    args = parser.parse_args()

    if args.report:
        report(exclude_sessions=tuple(args.exclude_session))
        return
    if not args.session_label:
        parser.error("--session-label is required for a run (or pass --report)")
    asyncio.run(run_session(args.session_label, args.calls, args.cloud_interval, args.skip_ollama))
    print()
    report(exclude_sessions=tuple(args.exclude_session))


if __name__ == "__main__":
    main()

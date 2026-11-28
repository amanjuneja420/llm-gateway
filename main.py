"""
LLM Gateway MVP
===============
Single-endpoint FastAPI gateway that routes prompts between two local Ollama
models using a heuristic (see router.py), semantically caches similar prompts
to skip redundant model calls (see cache.py), logs every request to SQLite
(see db.py), and fails over through a three-tier chain - Ollama, then
Gemini, then Groq - if the routed local call fails (see backends.py's
Backend classes and chat() below).

Phase 1 additions on top of that: a GET /health endpoint, a per-request
correlation ID threaded through the cache/router/model-call/log path, input
validation on the prompt, and cache persistence across restarts (see
lifespan() below and cache.py's save()/load()).

Phase 2: call_ollama()/call_gemini() were pulled out into backends.py as
OllamaBackend/GeminiBackend, both implementing the same Backend interface
(generate(prompt) -> BackendResponse) - a pure refactor, chat()'s behavior
was unchanged by it. Groq was then added as a third backend and the
failover chain extended to try all three in order, stopping at the first
success (see the loop in chat() below) and returning 502 only if all three
fail. served_by ("ollama"/"gemini"/"groq"/"cache") records which one
actually answered; failed_over is explicitly `served_by in ("gemini",
"groq")`, kept for backward compatibility with Phase 1's simpler two-tier
framing - it's True only when an actual backend failover occurred, and
False for both "ollama" and "cache" (a cache hit is the healthy fast path,
not a failover, and is set explicitly rather than relying on a default).

Rate limiting: a per-client-key token bucket (rate_limiter.py), checked at
the very start of chat() before anything else runs. The client key is
whatever the X-API-Key header holds - not validated against any real
authentication, this is rate limiting only. Over the limit returns 429
with a Retry-After header; nothing is logged to gateway.db for a
rate-limited request, same as a 400 or the all-backends-failed 502 - there
was no request the gateway actually attempted to answer.

Trained router (optional, off by default): train_classifier.py fits a
logistic regression on ~49 hand-judged examples from eval_set.csv and
saves it to router_classifier.pkl. That is a small dataset for a 384-dim
embedding input, and cross-validation showed it: the classifier collapsed
to always predicting "1.5b" (see README.md's "Results & verification" for
the actual numbers and the majority-class-baseline comparison that
exposes this). It is NOT wired in as the default - `?router=trained` on
POST /chat opts into it for exactly one request, so both routers stay
live and comparable side by side rather than one confidently replacing
the other on this little evidence. Falls back to the heuristic (with
router_mode reflecting what actually ran) if the pickle file is missing.

POST /chat/stream: a streaming variant of /chat, motivated specifically by
this being CPU-only hardware where a single qwen2.5:3b generation can take
60+ seconds (measured earlier - see "Results & verification") - waiting
that long for one lump response is a worse experience than watching tokens
arrive as Ollama produces them, even though the total time is the same.
This is NOT a general-purpose feature clone of /chat: it talks to Ollama
directly (bypassing backends.py's Backend abstraction, which returns one
complete response and isn't shaped for token-by-token output), checks the
semantic cache first (a cache hit streams back as a single token event
immediately - there's no reason to fake a slow stream for something
already fully known), and applies the same rate limiting as /chat. It
deliberately does NOT fail over to Gemini/Groq on an Ollama failure -
falling back mid-stream would mean either buffering the whole cloud
response before showing anything (defeating the point of streaming) or
mixing partial local output with a restarted cloud response, both worse
than a clean error event. It also does NOT support `?router=trained` -
kept simple and heuristic-only, since this endpoint's job is proving out
streaming, not re-implementing every /chat option. See chat_stream() below
for the SSE event shapes and why a client disconnect mid-stream is never
logged to gateway.db (a second, deliberate gap alongside /chat's
all-backends-failed 502 path - see README's Known Limitations).
"""

import asyncio
import json
import os
import pickle
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backends import GeminiBackend, GroqBackend, OllamaBackend
from config import (
    GEMINI_MODEL,
    GEMINI_TIMEOUT_SECONDS,
    GROQ_MODEL,
    GROQ_TIMEOUT_SECONDS,
    OLLAMA_TIMEOUT_SECONDS,
    OLLAMA_URL,
)
from rate_limiter import RateLimiter
from cache import SIMILARITY_THRESHOLD, SemanticCache
from db import init_db, log_request
from router import route

load_dotenv()  # reads .env in the project root, if present; no-op otherwise

# Lightweight reachability check for /health - lists local models instead of
# running a real generation, so it doesn't cost CPU time or tie up a model.
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
# Same models-list endpoint used to pick GEMINI_MODEL (config.py), reused here as
# the cheap reachability check for /health (lists models instead of
# generating anything).
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
# Same models-list endpoint used to pick GROQ_MODEL (config.py), reused as the
# /health reachability check, consistent with how Ollama/Gemini are checked.
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

# /health uses a short timeout of its own - it should fail fast, not wait
# anywhere near as long as a real generation call would.
HEALTH_CHECK_TIMEOUT_SECONDS = 5.0

# Prompts longer than this are rejected with 400 rather than silently
# accepted and passed to a model. 2000 chars is generous for the kind of
# short-to-medium prompts this gateway is exercised with (the benchmark's
# longest prompt is well under 300 chars) while still catching obviously
# oversized/malformed input.
MAX_PROMPT_LENGTH = 2000

# Rate limiting: token bucket, per client key, keyed by this header. Not a
# real auth mechanism - a client can send any value here, or none at all
# (bucketed under "anonymous"). 10/minute is a reasonable default for a
# single-instance MVP with no real auth in front of it; both numbers are
# named constants so they're trivial to retune.
RATE_LIMIT_HEADER = "X-API-Key"
RATE_LIMIT_REQUESTS = 10
RATE_LIMIT_WINDOW_SECONDS = 60.0
ANONYMOUS_CLIENT_KEY = "anonymous"

# Loaded once at startup - loading the sentence-transformer per request would
# dominate latency and defeat the point of caching.
cache = SemanticCache()

# Single-flight registry for cache misses - the fix for the race that
# load_test.py found (README "Real concurrent load test", Finding 1).
# chat() used to do find() -> await backend (seconds to minutes) -> add(),
# so N near-identical requests arriving together all missed and all called
# the model. Now the first miss registers here as "in flight", with a
# Future that will hold its answer; any later request whose embedding is
# >= SIMILARITY_THRESHOLD to an in-flight prompt awaits that Future instead
# of calling a backend. Matching is by embedding, the same test the cache
# uses, because the cache matches by meaning, not exact text.
#
# Why no lock: find() + _find_inflight() + registering are all synchronous
# (no await between them), and asyncio only switches coroutines at an
# await, so two requests can't both see "nothing in flight" and both
# become the leader. Same idea as the deep /health single-flight below.
# Scope: one process. Multiple uvicorn workers would each have their own
# registry (and their own cache); that would need a shared store.
_inflight: dict[str, tuple] = {}  # request_id -> (embedding, asyncio.Future)


def _find_inflight(embedding) -> "asyncio.Future | None":
    best_future, best_score = None, SIMILARITY_THRESHOLD
    for other_embedding, future in _inflight.values():
        score = float(other_embedding @ embedding)
        if score >= best_score:
            best_future, best_score = future, score
    return best_future

rate_limiter = RateLimiter(capacity=RATE_LIMIT_REQUESTS, window_seconds=RATE_LIMIT_WINDOW_SECONDS)

# Optional trained router (see the module docstring's "Trained router"
# section for why this isn't the default). Labels the classifier was
# trained on are "1.5b"/"3b" strings (see train_classifier.py), not the
# full Ollama model names - map back here.
ROUTER_CLASSIFIER_PATH = "router_classifier.pkl"
TRAINED_LABEL_TO_MODEL = {"1.5b": "qwen2.5:1.5b", "3b": "qwen2.5:3b"}
try:
    with open(ROUTER_CLASSIFIER_PATH, "rb") as f:
        router_classifier = pickle.load(f)
except FileNotFoundError:
    router_classifier = None


def route_prompt(prompt: str, router_mode: str) -> tuple[str, str]:
    """
    Returns (model_name, actual_router_mode_used). actual_router_mode_used
    can differ from the requested router_mode: "trained" silently falls
    back to "heuristic" if router_classifier.pkl hasn't been trained yet,
    rather than erroring a request over a missing optional file.
    """
    if router_mode == "trained" and router_classifier is not None:
        embedding = cache.embed(prompt)
        label = router_classifier.predict(embedding.reshape(1, -1))[0]
        return TRAINED_LABEL_TO_MODEL[label], "trained"
    return route(prompt), "heuristic"

# One Backend instance per router-selectable local model, keyed by the exact
# model name route() returns, so chat() can do ollama_backends[model_used]
# without an if/elif per model. Both share OLLAMA_URL/OLLAMA_TIMEOUT_SECONDS
# as constructor args (rather than backends.py hardcoding them) so tests can
# monkeypatch a single instance's base_url to simulate a local failure
# without touching real Ollama or the other model's backend.
ollama_backends = {
    "qwen2.5:1.5b": OllamaBackend(
        model="qwen2.5:1.5b", base_url=OLLAMA_URL, timeout=OLLAMA_TIMEOUT_SECONDS
    ),
    "qwen2.5:3b": OllamaBackend(
        model="qwen2.5:3b", base_url=OLLAMA_URL, timeout=OLLAMA_TIMEOUT_SECONDS
    ),
}
gemini_backend = GeminiBackend(
    model=GEMINI_MODEL, api_key=GEMINI_API_KEY, timeout=GEMINI_TIMEOUT_SECONDS
)
groq_backend = GroqBackend(model=GROQ_MODEL, api_key=GROQ_API_KEY, timeout=GROQ_TIMEOUT_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    loaded = cache.load()
    if loaded:
        print(f"Loaded {loaded} cache entries from disk (cache_state.json/.npz)")
    yield
    saved = await cache.save()
    if saved:
        print(f"Saved {saved} cache entries to disk (cache_state.json/.npz)")
    # Each backend holds one shared httpx.AsyncClient across its whole
    # lifetime now (see backends.py) instead of a new one per call - release
    # its connection pool cleanly on shutdown rather than letting it leak.
    for backend in (*ollama_backends.values(), gemini_backend, groq_backend):
        await backend.aclose()


app = FastAPI(title="LLM Gateway MVP", lifespan=lifespan)


class ChatRequest(BaseModel):
    prompt: str


class ChatResponse(BaseModel):
    response: str
    model_used: str
    cache_hit: bool
    latency_ms: float
    failed_over: bool = False
    served_by: str = "ollama"  # "ollama" | "gemini" | "groq" | "cache"
    router_mode: str = "heuristic"  # "heuristic" | "trained" - see route_prompt() above
    request_id: str


async def _check_ollama_health() -> str:
    try:
        async with httpx.AsyncClient(timeout=HEALTH_CHECK_TIMEOUT_SECONDS) as client:
            resp = await client.get(OLLAMA_TAGS_URL)
            return "up" if resp.status_code == 200 else "down"
    except Exception:
        return "down"


# Deep checks: one tiny real generation against the exact model the
# failover chain uses. The shallow models-list check below can't catch a
# retired model - reliability_test.py's session 1 found gemini-2.5-flash
# still listed in /v1beta/models while every generateContent call to it
# returned 404, so a shallow /health reported "up" for a tier that could
# not serve a single request. Deep mode costs one small request of quota
# per tier per call, which is why it's opt-in (?deep=true) rather than the
# default.
GEMINI_GENERATE_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
)
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
HEALTH_PROBE_PROMPT = "Reply with the word ok."


# Each extractor mirrors the parse in the matching backends.py generate(),
# so "up" means the response is one the failover code can actually use - a
# 200 with no candidates (e.g. a safety block) or an empty choices list
# would make GeminiBackend/GroqBackend raise, and failover would skip the
# tier, so deep health must not call it "up" either.
def _gemini_text(data: dict) -> str:
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _groq_text(data: dict) -> str:
    return data["choices"][0]["message"]["content"]


def _health_status(resp: httpx.Response, extract) -> str:
    if resp.status_code == 429:
        return "rate_limited"
    if resp.status_code != 200:
        return f"down (HTTP {resp.status_code})"
    try:
        text = extract(resp.json())
    except (KeyError, IndexError, TypeError, ValueError):
        return "down (unusable response)"
    if not isinstance(text, str):
        return "down (unusable response)"
    return "up"


# Deep probes get the tier's own failover timeout, not the 5s shallow one:
# the question a deep check answers is "would a real failover to this tier
# succeed right now?", and the reliability study measured gemini-3.5-flash's
# successful calls at ~28s median - a 5s probe would report "down" for a
# tier that is actually serving. "timeout" is reported separately from
# "down (HTTP 404)" so a slow tier is never mistaken for a retired model.
#
# Because a deep probe can now run for up to 60s and spends real quota, two
# guards stop a fast-polling monitor from stacking billable generations
# (which would also eat the quota real failover requests need):
#   - single-flight: concurrent deep /health calls share one in-flight probe
#     per tier (same asyncio.Future idea as the fix for the cache race);
#   - a short result cache: a finished probe is reused for
#     DEEP_PROBE_CACHE_SECONDS, so at most one generation per tier per window.
DEEP_PROBE_CACHE_SECONDS = 30.0
_deep_probe_results: dict[str, tuple[float, str]] = {}
_deep_probe_inflight: dict[str, asyncio.Task] = {}


async def _coalesced_deep_probe(tier: str, probe) -> str:
    cached = _deep_probe_results.get(tier)
    if cached and time.monotonic() - cached[0] < DEEP_PROBE_CACHE_SECONDS:
        return cached[1]
    task = _deep_probe_inflight.get(tier)
    if task is None:
        task = asyncio.create_task(probe())
        _deep_probe_inflight[tier] = task

        def _done(t: asyncio.Task) -> None:
            _deep_probe_inflight.pop(tier, None)
            if not t.cancelled() and t.exception() is None:
                _deep_probe_results[tier] = (time.monotonic(), t.result())

        task.add_done_callback(_done)
    # shield: one caller disconnecting must not cancel the probe the
    # other waiting callers share.
    return await asyncio.shield(task)


async def _probe_gemini_deep() -> str:
    try:
        async with httpx.AsyncClient(timeout=GEMINI_TIMEOUT_SECONDS) as client:
            resp = await client.post(
                GEMINI_GENERATE_URL,
                headers={"x-goog-api-key": GEMINI_API_KEY},
                json={"contents": [{"parts": [{"text": HEALTH_PROBE_PROMPT}]}]},
            )
        return _health_status(resp, _gemini_text)
    except httpx.TimeoutException:
        return "timeout"
    except Exception:
        return "down"


async def _probe_groq_deep() -> str:
    try:
        async with httpx.AsyncClient(timeout=GROQ_TIMEOUT_SECONDS) as client:
            resp = await client.post(
                GROQ_CHAT_URL,
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={
                    "model": GROQ_MODEL,
                    "messages": [{"role": "user", "content": HEALTH_PROBE_PROMPT}],
                },
            )
        return _health_status(resp, _groq_text)
    except httpx.TimeoutException:
        return "timeout"
    except Exception:
        return "down"


async def _check_gemini_health(deep: bool = False) -> str:
    if not GEMINI_API_KEY:
        return "unconfigured"
    if deep:
        return await _coalesced_deep_probe("gemini", _probe_gemini_deep)
    try:
        async with httpx.AsyncClient(timeout=HEALTH_CHECK_TIMEOUT_SECONDS) as client:
            resp = await client.get(
                GEMINI_MODELS_URL, headers={"x-goog-api-key": GEMINI_API_KEY}
            )
            return "up" if resp.status_code == 200 else "down"
    except Exception:
        return "down"


async def _check_groq_health(deep: bool = False) -> str:
    if not GROQ_API_KEY:
        return "unconfigured"
    if deep:
        return await _coalesced_deep_probe("groq", _probe_groq_deep)
    try:
        async with httpx.AsyncClient(timeout=HEALTH_CHECK_TIMEOUT_SECONDS) as client:
            resp = await client.get(
                GROQ_MODELS_URL, headers={"Authorization": f"Bearer {GROQ_API_KEY}"}
            )
            return "up" if resp.status_code == 200 else "down"
    except Exception:
        return "down"


@app.get("/health")
async def health(deep: bool = False) -> dict:
    """
    Lightweight reachability check for all three backends - lists models
    rather than generating anything, so it's fast and doesn't cost
    CPU/quota. Doesn't touch the cache, router, or DB; this is purely "can
    we reach these three services right now".

    The three checks run concurrently (asyncio.gather), not one after
    another: each has its own HEALTH_CHECK_TIMEOUT_SECONDS=5.0 timeout, so
    a sequential worst case (all three actually timing out) took up to 15s
    for one /health call; concurrently, the same worst case takes ~5s -
    however long the single slowest check takes, not the sum of all three.

    Default (shallow) = liveness: can we reach each service at all. With
    ?deep=true = readiness for the cloud tiers: one tiny real generation
    against the exact GEMINI_MODEL / GROQ_MODEL the failover chain uses, so
    a retired or misnamed model reports "down" instead of "up" (see the
    comment above _check_gemini_health for the incident that motivated it).
    Ollama stays a /api/tags check either way - a real local generation on
    CPU can take longer than the 5s health timeout. Deep cloud probes use
    each tier's own failover timeout (up to 60s for Gemini) and report
    "up", "timeout", "rate_limited", "down (HTTP <code>)" or
    "down (unusable response)", so a slow or throttled tier isn't confused
    with a retired model. Deep results are single-flighted and cached for
    DEEP_PROBE_CACHE_SECONDS per tier, so polling can't stack generations.
    """
    ollama_status, gemini_status, groq_status = await asyncio.gather(
        _check_ollama_health(), _check_gemini_health(deep), _check_groq_health(deep)
    )
    return {
        "gateway": "up",
        "mode": "deep" if deep else "shallow",
        "ollama": ollama_status,
        "gemini": gemini_status,
        "groq": groq_status,
        "cache_size": len(cache),
    }


async def _generate_with_failover(req: "ChatRequest", router: str, request_id: str) -> dict:
    """The cache-miss path of chat(): route, then walk the failover chain."""
    routed_model, router_mode_used = route_prompt(req.prompt, router)
    # Three-tier failover chain, tried in order, stopping at the first
    # success. This is still NOT a circuit breaker - no failure counter, no
    # open/half-open state, no cooldown. Every request independently starts
    # at Ollama; only that one request's own failures decide how far down
    # the chain it falls. "Fails" means any exception out of generate() -
    # a raised error (connection refused, HTTP 4xx/5xx) or a timeout past
    # that backend's own configured timeout (OLLAMA_TIMEOUT_SECONDS is also
    # the original failover trigger threshold from Phase 0).
    backend_chain = [
        ("ollama", ollama_backends[routed_model]),
        ("gemini", gemini_backend),
        ("groq", groq_backend),
    ]

    served_by = None
    model_used = None
    response_text = None
    load_duration_ms = None
    eval_count = None
    eval_duration_ms = None
    failures = []

    for tier_name, backend in backend_chain:
        try:
            backend_response = await backend.generate(req.prompt)
        except Exception as exc:
            failures.append(f"{tier_name} ({type(exc).__name__})")
            print(f"[{request_id}] {tier_name} backend failed: {type(exc).__name__}: {exc}")
            continue

        served_by = tier_name
        model_used = backend_response.model_name
        response_text = backend_response.text
        load_duration_ms = backend_response.load_duration_ms
        eval_count = backend_response.eval_count
        eval_duration_ms = backend_response.eval_duration_ms
        break

    if served_by is None:
        # All three backends failed for this request - a clear 502 instead
        # of an unhandled exception turning into a generic 500. Nothing is
        # cached or logged to gateway.db in this case, same as a validation
        # failure above: there's no successful response to record.
        raise HTTPException(
            status_code=502,
            detail=f"All backends failed for this request: {'; '.join(failures)}",
        )

    # Explicit membership check, not `served_by != "ollama"`: failed_over
    # means "an actual backend failover occurred", true only for gemini/groq.
    # served_by can't be "cache" here (that path already returned above),
    # but spelling it out this way doesn't rely on that being true forever.
    failed_over = served_by in ("gemini", "groq")
    return {
        "served_by": served_by,
        "model_used": model_used,
        "response_text": response_text,
        "load_duration_ms": load_duration_ms,
        "eval_count": eval_count,
        "eval_duration_ms": eval_duration_ms,
        "failed_over": failed_over,
        "router_mode": router_mode_used,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    x_api_key: Annotated[str | None, Header(alias=RATE_LIMIT_HEADER)] = None,
    router: str = "heuristic",  # query param: ?router=trained opts into the experimental classifier
) -> ChatResponse:
    # Rate limit check first, before anything else runs - cheapest possible
    # rejection for a client over its limit. Not logged to gateway.db, same
    # as a validation failure or the all-backends-failed 502 below: there
    # was no request the gateway actually attempted to answer.
    client_key = x_api_key or ANONYMOUS_CLIENT_KEY
    allowed, retry_after = rate_limiter.check(client_key)
    if not allowed:
        retry_after_seconds = max(1, round(retry_after))
        # Read capacity/window_seconds off the live rate_limiter object,
        # not the RATE_LIMIT_REQUESTS/RATE_LIMIT_WINDOW_SECONDS constants
        # directly - main.rate_limiter can be swapped out (see
        # test_rate_limit.py), and this message should describe whatever
        # limiter is actually enforcing the check above, not always the
        # production defaults.
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit exceeded: {rate_limiter.capacity:.0f} requests per "
                f"{rate_limiter.window_seconds:.0f}s per {RATE_LIMIT_HEADER}. "
                f"Retry after {retry_after_seconds}s."
            ),
            headers={"Retry-After": str(retry_after_seconds)},
        )

    # Generated once per request and carried through every observable
    # artifact of handling it - the DB log row and the response itself, plus
    # any print() emitted along the way (see the failover branch below) - so
    # one request's full path through the system can be traced by grepping
    # for this one value.
    request_id = str(uuid.uuid4())
    start = time.perf_counter()

    if not req.prompt or not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt must not be empty or whitespace-only")
    if len(req.prompt) > MAX_PROMPT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"prompt exceeds MAX_PROMPT_LENGTH ({MAX_PROMPT_LENGTH} chars)",
        )

    cached_entry, query_embedding = cache.find(req.prompt)
    if cached_entry is not None:
        latency_ms = (time.perf_counter() - start) * 1000
        # failed_over is set explicitly here, not left to the ChatResponse
        # default: a cache hit is the healthy fast path, not a failover, and
        # that shouldn't be an implicit fact someone could break by changing
        # a default elsewhere later. failed_over is only ever True when
        # served_by is "gemini" or "groq" specifically - see the assignment
        # below the backend_chain loop for the miss path's equivalent.
        log_request(
            req.prompt,
            "cache",
            True,
            latency_ms,
            request_id=request_id,
            served_by="cache",
            failed_over=False,
        )
        return ChatResponse(
            response=cached_entry.response,
            model_used="cache",
            cache_hit=True,
            latency_ms=latency_ms,
            served_by="cache",
            failed_over=False,
            router_mode="heuristic",  # a cache hit never routes at all - moot, but explicit
            request_id=request_id,
        )

    # Not in the cache - but maybe a near-identical prompt is already being
    # answered by another request. If so, wait for that answer instead of
    # calling a backend again (single-flight; see _inflight above).
    shared = None
    while (leader := _find_inflight(query_embedding)) is not None:
        # shield: if THIS client goes away, don't cancel the shared Future
        # other requests are waiting on. If the leader failed, its error
        # (e.g. the all-backends-failed 502) is raised here too, so
        # followers never hang.
        try:
            shared = await asyncio.shield(leader)
            break
        except asyncio.CancelledError:
            this_task = asyncio.current_task()
            if not leader.cancelled() or (this_task is not None and getattr(this_task, "cancelling", lambda: 0)()):
                raise  # this request itself was cancelled - never start a model call for it
            # The leader was cancelled, not failed. Loop and look again
            # instead of calling the model directly: the first follower to
            # wake finds nothing in flight and becomes the new leader
            # (registering synchronously below), and every other follower
            # then finds it and waits on it - one replacement call, not N.
    if shared is not None:
        latency_ms = (time.perf_counter() - start) * 1000
        # Logged and returned as a cache hit: no model call was made for
        # this request, which is exactly what a cache hit means.
        log_request(
            req.prompt,
            "cache",
            True,
            latency_ms,
            request_id=request_id,
            served_by="cache",
            failed_over=False,
        )
        return ChatResponse(
            response=shared["response_text"],
            model_used="cache",
            cache_hit=True,
            latency_ms=latency_ms,
            served_by="cache",
            failed_over=False,
            router_mode="heuristic",
            request_id=request_id,
        )

    future = asyncio.get_running_loop().create_future()
    _inflight[request_id] = (query_embedding, future)
    try:
        result = await _generate_with_failover(req, router, request_id)
        # add() before resolving the Future and leaving _inflight, with no
        # await in between: a new request always sees this prompt either
        # in flight or in the cache, never in neither.
        cache.add(req.prompt, query_embedding, result["response_text"], result["model_used"])
        future.set_result(result)
    except BaseException as exc:
        if not future.done():
            if isinstance(exc, asyncio.CancelledError):
                future.cancel()
            else:
                future.set_exception(exc)
                future.exception()  # mark retrieved: no "never retrieved" warning when nobody was waiting
        raise
    finally:
        _inflight.pop(request_id, None)

    served_by = result["served_by"]
    model_used = result["model_used"]
    response_text = result["response_text"]
    load_duration_ms = result["load_duration_ms"]
    eval_count = result["eval_count"]
    eval_duration_ms = result["eval_duration_ms"]
    failed_over = result["failed_over"]
    router_mode_used = result["router_mode"]

    # Persist immediately rather than only on clean shutdown (see lifespan()
    # above) - a crash or force-kill doesn't fire ASGI shutdown handlers, and
    # in practice that's exactly when you'd most want the cache not to be
    # lost. save() snapshots synchronously then writes in a worker thread
    # (see cache.py) specifically so this full-file rewrite on every new
    # entry doesn't block the event loop - it turned out NOT to be cheap
    # enough to ignore, see README's Known Limitations on this.
    await cache.save()

    latency_ms = (time.perf_counter() - start) * 1000
    log_request(
        req.prompt,
        model_used,
        False,
        latency_ms,
        load_duration_ms=load_duration_ms,
        eval_count=eval_count,
        eval_duration_ms=eval_duration_ms,
        failed_over=failed_over,
        request_id=request_id,
        served_by=served_by,
    )

    return ChatResponse(
        response=response_text,
        model_used=model_used,
        cache_hit=False,
        latency_ms=latency_ms,
        served_by=served_by,
        failed_over=failed_over,
        router_mode=router_mode_used,
        request_id=request_id,
    )


def _sse_event(data: dict) -> str:
    """One Server-Sent Events frame: `data: <json>\\n\\n`. A plain JSON
    payload with an explicit "type" field ("token" | "done" | "error")
    rather than a magic sentinel string (e.g. OpenAI-style "[DONE]") - a
    client just parses every frame the same way and switches on "type"."""
    return f"data: {json.dumps(data)}\n\n"


@app.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    x_api_key: Annotated[str | None, Header(alias=RATE_LIMIT_HEADER)] = None,
) -> StreamingResponse:
    """
    Streaming variant of /chat - see the module docstring's "POST
    /chat/stream" section for why this exists and what it deliberately
    doesn't do (no failover, no ?router=trained).

    Event shapes (each an SSE `data: {...}` frame):
      {"type": "token", "text": "..."}                                one per chunk of generated text
      {"type": "done", "model_used", "cache_hit", "served_by",
       "latency_ms", "request_id"}                                    exactly one, terminal
      {"type": "error", "detail": "..."}                               terminal, in place of "done", if Ollama fails

    Same rate limiting and input validation as /chat, checked before the
    streaming response is even opened - a rejected request gets a normal
    429/400 JSON response, not a stream.
    """
    client_key = x_api_key or ANONYMOUS_CLIENT_KEY
    allowed, retry_after = rate_limiter.check(client_key)
    if not allowed:
        retry_after_seconds = max(1, round(retry_after))
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit exceeded: {rate_limiter.capacity:.0f} requests per "
                f"{rate_limiter.window_seconds:.0f}s per {RATE_LIMIT_HEADER}. "
                f"Retry after {retry_after_seconds}s."
            ),
            headers={"Retry-After": str(retry_after_seconds)},
        )

    request_id = str(uuid.uuid4())

    if not req.prompt or not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt must not be empty or whitespace-only")
    if len(req.prompt) > MAX_PROMPT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"prompt exceeds MAX_PROMPT_LENGTH ({MAX_PROMPT_LENGTH} chars)",
        )

    start = time.perf_counter()
    cached_entry, query_embedding = cache.find(req.prompt)

    if cached_entry is not None:
        # Cache hit: nothing to stream token-by-token, since the full
        # response is already known - send it as one token event, then
        # done, immediately. Logged before streaming starts since the
        # full outcome is already known (unlike the miss path below).
        latency_ms = (time.perf_counter() - start) * 1000
        log_request(
            req.prompt, "cache", True, latency_ms,
            request_id=request_id, served_by="cache", failed_over=False,
        )

        async def cached_stream():
            yield _sse_event({"type": "token", "text": cached_entry.response})
            yield _sse_event({
                "type": "done", "model_used": "cache", "cache_hit": True,
                "served_by": "cache", "latency_ms": latency_ms, "request_id": request_id,
            })

        return StreamingResponse(
            cached_stream(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    routed_model = route(req.prompt)  # heuristic only - see module docstring

    async def event_stream():
        full_text_parts: list[str] = []
        final_chunk: dict = {}
        try:
            async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT_SECONDS) as client:
                async with client.stream(
                    "POST",
                    OLLAMA_URL,
                    json={
                        "model": routed_model,
                        "prompt": req.prompt,
                        "stream": True,
                        "keep_alive": "30m",
                    },
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        token = chunk.get("response", "")
                        if token:
                            full_text_parts.append(token)
                            yield _sse_event({"type": "token", "text": token})
                        if chunk.get("done"):
                            final_chunk = chunk
        except Exception as exc:
            # Ollama failed mid-stream (or before it started) - no
            # failover here (see module docstring for why), just a clean
            # terminal error event. Nothing is cached or logged, same
            # reasoning as /chat's all-backends-failed 502 path: there's
            # no successful response to record.
            yield _sse_event({"type": "error", "detail": f"{type(exc).__name__}: {exc}"})
            return

        # Reached only if the loop above ran to completion. If the client
        # disconnects mid-stream instead, ASGI tears this generator down
        # via GeneratorExit at whichever `yield` it was last suspended on
        # - that propagates straight out (it's a BaseException, not caught
        # by `except Exception` above) and everything below is simply
        # never reached. That means a disconnected stream is never cached
        # or logged to gateway.db - a second unlogged path alongside the
        # 502 case above, deliberately not worked around by trying to log
        # a partial response with no real eval_count/eval_duration from
        # Ollama's own final chunk. See README's Known Limitations.
        latency_ms = (time.perf_counter() - start) * 1000
        full_text = "".join(full_text_parts)
        load_duration_ms = final_chunk.get("load_duration", 0) / 1e6
        eval_count = final_chunk.get("eval_count", 0)
        eval_duration_ms = final_chunk.get("eval_duration", 0) / 1e6

        cache.add(req.prompt, query_embedding, full_text, routed_model)
        await cache.save()  # see /chat's chat() for why this is immediate, not shutdown-only, and why it's awaited (runs the actual write in a thread)

        log_request(
            req.prompt, routed_model, False, latency_ms,
            load_duration_ms=load_duration_ms, eval_count=eval_count,
            eval_duration_ms=eval_duration_ms, failed_over=False,
            request_id=request_id, served_by="ollama",
        )
        yield _sse_event({
            "type": "done", "model_used": routed_model, "cache_hit": False,
            "served_by": "ollama", "latency_ms": latency_ms, "request_id": request_id,
        })

    return StreamingResponse(
        event_stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

"""
Backend configuration shared by main.py and reliability_test.py.
==================================================================
Which model each failover tier calls, and how long it gets before the call
counts as failed. Kept in its own small module (no heavy imports) so
reliability_test.py measures exactly what the gateway runs: it imports
these values instead of keeping copies that could drift. Importing main.py
for them instead would load the sentence-transformer model (~20s) for no
reason.
"""

OLLAMA_URL = "http://localhost:11434/api/generate"
# Also the failover trigger threshold: any Ollama call that runs past this
# many seconds (or raises any other exception) counts as a failure and gets
# retried against Gemini - see main.py's chat().
OLLAMA_TIMEOUT_SECONDS = 120.0

# Model selection history, in order:
#   1. gemini-1.5-flash (originally planned) - deprecated, 404s on the live
#      API. Confirmed by querying https://generativelanguage.googleapis.com
#      /v1beta/models for this key and finding it absent from the list.
#   2. gemini-3.1-flash (considered next, on the assumption a newer point
#      release would exist) - does NOT exist on the live API either.
#      Confirmed the same way: absent from /v1beta/models. Only
#      gemini-3.1-flash-lite/-lite-preview/-image/-image-preview/-tts-preview
#      exist under the 3.1 line, not a plain gemini-3.1-flash.
#   3. gemini-3.8-flash (newest flash model actually in the list) - exists,
#      but unreliable in real testing: 4 of 6 real generateContent calls
#      across two separate testing sessions returned 503 Service
#      Unavailable (likely an overloaded/rate-limited preview-tier model).
#   4. gemini-2.5-flash (chosen) - 4 of 4 real generateContent calls
#      succeeded across the same testing sessions. This is the failover
#      backend for when the local model has already failed, so a model
#      that reliably answers beats a newer one that occasionally doesn't -
#      picked on that basis, not because it's the newest available.
#   5. 2026-11-28: reliability_test.py's session 1 found gemini-2.5-flash
#      retired for new users - 10/10 calls returned 404, while the model
#      was still listed in /v1beta/models. Its replacement is being chosen
#      by the remaining reliability sessions (see README's "Backend
#      reliability study"), not by guessing.
#   6. gemini-3.5-flash (provisional) - after sessions 1-2 (2026-11-28
#      evening), tied best with 3.6-flash at 4/10 successes and had the
#      lower latency tail (p95 ~38s vs ~43s). 3.7-flash, 3.8-flash and
#      gemini-flash-latest went 0/10+ (429s, 503s, timeouts).
#   7. gemini-3.5-flash (current, confirmed) - after all 4 sessions
#      (2026-11-28/29, 340 completed calls). Still tied with 3.6-flash: 12/30 each
#      overall, and 8/10 each in session 4, the only session run on a
#      fresh daily quota. Kept 3.5 on the tie-break: tighter slow tail
#      (p95 ~36s vs ~42s). Session 3 (Sat night) was almost all 429s
#      from our own exhausted free quota, not provider unreliability.
#      3.7/3.8/flash-latest went 0/100 combined. Gemini is a slow
#      (~30s), quota-bound middle tier on the free plan; Groq went 80/80.
GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_TIMEOUT_SECONDS = 60.0

# Picked by querying Groq's live /openai/v1/models list for this key rather
# than assuming a name (same lesson as the Gemini model situation above).
# The full list returned: meta-llama/llama-prompt-guard-2-86m/-22m (input
# classifiers, not instruction models), groq/compound and compound-mini
# (Groq's own agentic/tool-calling wrapper - unpredictable for a plain
# completions call, since it may invoke tools on its own), canopylabs/
# orpheus-v1-english and orpheus-arabic-saudi (text-to-speech),
# whisper-large-v3 and whisper-large-v3-turbo (speech-to-text),
# qwen/qwen3.6-27b and qwen3.8-27b, allam-2-7b (Arabic-focused),
# openai/gpt-oss-120b, openai/gpt-oss-20b, and openai/gpt-oss-safeguard-20b.
# Of the plain instruction-following chat models, gpt-oss-20b is the
# smallest/fastest (this failover tier only gets used after Ollama AND
# Gemini have both already failed, so low latency matters) - a real test
# call returned in ~39ms server-side (via the response's
# usage.completion_time) and 3/3 test prompts succeeded.
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_TIMEOUT_SECONDS = 30.0

"""Desktop Qwen4 thinking budgets and isolation of identical serial tool turns."""
from __future__ import annotations

import threading
import time
from contextlib import closing, contextmanager, nullcontext

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY
from serve.models.qwen4_tools import guidance
from serve.frontend import Event


THOUGHT_BUDGET = 6144
RETRY_BUDGET = 3072
TEXT_BUDGET = 12288


def serial_turn(req, tools, force):
    if (force or req.get("parallel_tool_calls") is not False or req.get("stream") is not True
            or req.get("tool_choice", "auto") != "auto" or req.get("store") is not False):
        return False
    meta = req.get("client_metadata")
    if not isinstance(meta, dict):
        return False
    for field in ("thread_id", "turn_id", "session_id", "x-codex-installation-id"):
        value = meta.get(field)
        if not isinstance(value, str) or not 0 < len(value) <= 128 or not value.strip():
            return False
    return meta["thread_id"] == meta["session_id"] == req.get("prompt_cache_key") and bool(guidance(tools))


def has_budget(req):
    thinking = req.get("thinking")
    return (any(req.get(k) is not None for k in ("reasoning_budget_tokens", "reasoning_budget", "thinking_budget_tokens"))
            or isinstance(thinking, dict) and thinking.get("budget_tokens") is not None)


def group_reasoning(events, clock=time.monotonic):
    """Send the first piece immediately. Join only adjacent reasoning deltas before the Responses assembler."""
    pending = []
    deadline = None
    for kind, item in events:
        if kind == "event" and item.kind == "reasoning" and item.text:
            now = clock()
            if deadline is None:
                deadline = now + 0.05
                yield kind, item
            else:
                pending.append(item.text)
                if len(pending) >= 16 or now >= deadline:
                    yield "event", Event("reasoning", "".join(pending))
                    pending.clear()
                    deadline = now + 0.05
            continue
        if pending:
            yield "event", Event("reasoning", "".join(pending))
            pending.clear()
        deadline = None
        yield kind, item
    if pending:
        yield "event", Event("reasoning", "".join(pending))


class SerialTurns:
    """A per-service gate keyed by the host's digest of the unmodified request bytes."""
    def __init__(self):
        self.changed = threading.Condition()
        self.active = {}

    @contextmanager
    def claim(self, digest, live, cancel, adaptive):
        retry = False
        with self.changed:
            while digest in self.active and not cancel.is_set():
                prior, can_wrap = self.active[digest]
                if not retry:
                    print("[desktop] identical serial turn waiting", flush=True)
                    retry = True
                if can_wrap and prior.state == "thinking" and not prior.answer_now.is_set():
                    prior.answer_now.set()
                    print("[desktop] identical serial turn requested answer-now", flush=True)
                self.changed.wait(0.25)
            acquired = not cancel.is_set()
            if acquired:
                self.active[digest] = (live, adaptive)
        try:
            yield retry if acquired else None
        finally:
            if acquired:
                with self.changed:
                    del self.active[digest]
                    self.changed.notify_all()

    def run(self, generate, req, tools, force, thinking, live, cancel, digest, *, default_budget=0):
        # Apply defaults after the API has resolved tool_choice and the model has resolved thinking.
        # Only coordinated retries need an identity. Never use a shared prompt cache key by itself.
        adaptive = bool(thinking and not force and not default_budget and not has_budget(req))
        serial = (isinstance(digest, bytes) and len(digest) == 32 and live is not None
                  and serial_turn(req, tools, force))
        owner = self.claim(digest, live, cancel, adaptive) if serial else nullcontext(False)
        with owner as retry:
            if retry is None or cancel.is_set():
                return
            if adaptive:
                budget = THOUGHT_BUDGET if tools else TEXT_BUDGET
                req = dict(req, reasoning_budget_tokens=RETRY_BUDGET if retry else budget)
            with closing(generate(req)) as stream:
                if thinking and req.get("stream") is True and req.get(LOGPROBS_KEY) is None:
                    yield from group_reasoning(stream)
                else:
                    yield from stream

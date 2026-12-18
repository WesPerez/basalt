"""Opt-in Qwen4 policy for a desktop host embedding Service. The reference template stays unchanged."""
from __future__ import annotations

import re
from contextlib import closing, contextmanager
from hashlib import sha256

from serve.idle_cache import IdleCacheGuard
from serve.models import qwen4_reasoning as reasoning
from serve.models.qwen4 import Qwen4
from serve.models.qwen4_stream import SerialTurns
from serve.models.qwen4_tools import guidance
from serve.service import Service

NO_TOOLS = (
    'No callable tools are available in this request. Answer in plain text using the supplied '
    'information. Do not emit a tool invocation or simulate execution. If required information '
    'is missing, briefly say what is missing instead of inventing it. Respect literal examples.')
SERIAL = (
    'The client accepts one tool call at a time. Call only the first outstanding tool, then wait '
    'for its result. If another is needed, call it in the next turn. Do not repeat completed calls.')
RESULTS = (
    'Match tool results to the corresponding calls. Use results already provided. '
    'Respect the requested final format, including any request for only a value.')
EXACT = ('Honor explicit output constraints exactly. For a bare answer or a verbatim copy, '
         'do not add formatting, punctuation, or any prefix or suffix.')
LITERAL = re.compile(r'<\s*/?(?:tool_call\b|function\s*=|parameter\s*=)|工具调用格式', re.I)
BARE = re.compile(r'\b(?:reply|echo|return|repeat|answer|output)(?:\s+with)?\s+(?:only|just)\b|'
                  r'\b(?:only|just)\s+(?:reply|echo|return|repeat|answer|output)\b|只(?:回答|回复|返回|输出)|原样输出', re.I)
ACCESS = re.compile(r'\b(?:read|open|run|search|file|shell|browse|tool)\b|文件|执行|搜索|联网', re.I)


def _add_hint(messages, hint):
    if messages and messages[0].get('role') == 'system':
        head = messages[0]
        old = head.get('content')
        if isinstance(old, str):
            return [dict(head, content=old + '\n\n' + hint), *messages[1:]]
        if isinstance(old, list):
            return [dict(head, content=[*old, dict(type='text', text=hint)]), *messages[1:]]
    return [dict(role='system', content=hint), *messages]


def _last_user(messages):
    for message in reversed(messages):
        if message.get('role') == 'user':
            content = message.get('content')
            if isinstance(content, str):
                return content
            return '\n'.join(p.get('text') or '' for p in content or () if isinstance(p, dict))
    return ''


def _long_content(content):
    if isinstance(content, str):
        return len(content) > 4096
    if isinstance(content, list):
        return sum(len(p['text']) for p in content if isinstance(p, dict) and isinstance(p.get('text'), str)) > 4096
    return False


def prompt_messages(messages, tools, force=None, *, serial=False, no_tools=False):
    """Make the hint depend on the retained history across ordinary follow-ups."""
    hints = []
    if tools and serial:
        hint = guidance(tools) if not force and not no_tools else ""
        if hint:
            messages = _add_hint(messages, hint)
        hints.append(SERIAL)
    if tools or (len(messages) > 1 and messages[-1].get('role') == messages[-2].get('role') == 'tool'):
        hints.append(RESULTS)
    if not tools and not force:
        query = _last_user(messages)
        if not LITERAL.search(query):
            long_history = any(_long_content(m.get('content')) for m in messages)
            if long_history or no_tools or any(m.get('role') in ('system', 'tool') for m in messages) or ACCESS.search(query):
                hints.append(NO_TOOLS)
            if not long_history and len(query) < 512 and BARE.search(query):
                hints.append(EXACT)
    return _add_hint(messages, '\n'.join(hints)) if hints else messages


class DesktopService(Service):
    """A desktop host can wrap dispatch with request_scope before preparing a request."""

    def __init__(self, *args, cache_settings=None, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.dialect, Qwen4):
            raise ValueError('The desktop policy requires the Qwen4 dialect')
        self.idle_cache = IdleCacheGuard(cache_settings or {})
        self.serial_turns = SerialTurns()

    @contextmanager
    def request_scope(self, req, *, responses_body=None):
        """Use the original Responses bytes only. The scope must include stream consumption."""
        ctx = self.request_ctx
        old = tuple(getattr(ctx, k, None) for k in ("serial", "no_tools", "response_digest"))
        digest = sha256(responses_body).digest() if responses_body else None
        ctx.serial = req.get("parallel_tool_calls") is False
        ctx.no_tools = req.get("tool_choice") == "none"
        ctx.response_digest = digest
        try:
            yield
        finally:
            ctx.serial, ctx.no_tools, ctx.response_digest = old

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, image_access=None):
        ctx = self.request_ctx
        messages = prompt_messages(messages, tools, force, serial=getattr(ctx, 'serial', False),
                                   no_tools=getattr(ctx, 'no_tools', False))
        if self.thinking_loop_tokens:
            messages = reasoning.clean_history(messages)
        return super().prepare(messages, tools, kwargs, max_new, force, image_access)

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None, session=None,
            live=None, stream_tools=True, pin_session=False):
        run = super().run

        def generate(req):
            stream = run(ids, thinking, tools, max_new, req, cancel, force=force, session=session,
                         live=live, stream_tools=stream_tools, pin_session=pin_session)
            with closing(stream):
                if thinking and self.thinking_loop_tokens and live is not None:
                    yield from reasoning.guarded_events(stream, live)
                else:
                    yield from stream

        digest = getattr(self.request_ctx, "response_digest", None)
        yield from self.serial_turns.run(generate, sampling or {}, tools, force, thinking, live, cancel, digest,
                                         default_budget=self.reasoning_budget_tokens)

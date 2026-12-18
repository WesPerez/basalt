"""Synthetic desktop tool requests. No user history or external tools."""
import hashlib
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from serve.live import LiveRequest
from serve.models import qwen4_stream as policy
from serve.models.qwen4_tools import guidance
from serve.tests.test_qwen4_desktop import Desktop, MockEngine, Qwen4, Qwen4Template, Tok, CALL, TOOLS
from serve.tool_calls import Event


def tool(name, field, text):
    return dict(name=name + "a1" * 12, description=text,
                parameters=dict(properties={field: dict(type="string")}, required=[field]))


EXEC = tool("codex_exec_", "input", "JavaScript tools.exec_command apply_patch")
CUA = tool("codex_js_", "code", "nodeRepl cua.getState cua.getTab")
META = dict(thread_id="A", session_id="A", turn_id="B", **{"x-codex-installation-id": "I"})
REQ = dict(stream=True, parallel_tool_calls=False, client_metadata=META, prompt_cache_key="A",
           store=False, tool_choice="auto", reasoning=dict(effort="xhigh"))
KEY = hashlib.sha256(b"synthetic turn").digest()


def live():
    return LiveRequest("test", None, None)


class Policy(unittest.TestCase):
    def setUp(self):
        self.gate = policy.SerialTurns()

    def run_turn(self, f, req=REQ, key=KEY, current=None, cancel=None, **kw):
        return self.gate.run(f, req, [EXEC], None, True, current or live(), cancel or threading.Event(), key, **kw)

    def test_scope(self):
        self.assertTrue(policy.serial_turn(REQ, [EXEC], None))
        self.assertTrue(policy.serial_turn(REQ, [CUA], None))
        self.assertFalse(policy.serial_turn(REQ, [EXEC], "forced"))
        self.assertFalse(policy.serial_turn(REQ, [dict(CUA, description="cua.getState cua.getTab")], None))
        self.assertFalse(policy.serial_turn(REQ, TOOLS, None))
        for field, wrong in (("stream", False), ("tool_choice", "none"), ("store", True),
                             ("parallel_tool_calls", True), ("client_metadata", {}), ("prompt_cache_key", "X"),
                             ("client_metadata", dict(META, turn_id=""))):
            self.assertFalse(policy.serial_turn(dict(REQ, **{field: wrong}), [EXEC], None))
        for changed in (dict(name="codex_exec_"), dict(parameters={}), dict(description="JavaScript")):
            self.assertFalse(guidance([dict(EXEC, **changed)]))
        self.assertEqual(guidance([CUA, EXEC]), guidance([EXEC, CUA]))
        self.assertNotIn("apply_patch", guidance([CUA]))
        self.assertNotIn("cua.getTab", guidance([EXEC]))

    def test_image_hint_requires_the_matching_executor(self):
        image = dict(EXEC, description=EXEC["description"] + " tools.view_image(path)")
        hint = "Reuse unchanged views"
        for tools in ([EXEC], [CUA], [EXEC, dict(CUA, description=CUA["description"] + " view_image")],
                      [EXEC, dict(image, parameters={})], [dict(image, description=EXEC["description"] + " preview_image")]):
            self.assertNotIn(hint, guidance(tools))
        self.assertEqual(guidance([image, EXEC, CUA]), guidance([CUA, EXEC, image]))
        self.assertEqual(guidance([image, image]).count(hint), 1)
        self.assertIn("full image when needed", guidance([image]))

    def test_budget_and_opt_out(self):
        def echo(req):
            yield "done", req
        self.assertEqual(list(self.run_turn(echo))[0][1]["reasoning_budget_tokens"], policy.THOUGHT_BUDGET)
        self.assertNotIn("reasoning_budget_tokens", REQ)
        for other in (dict(thinking_budget_tokens=0), dict(reasoning_budget=-1), dict(reasoning_budget_tokens=20),
                      dict(thinking=dict(budget_tokens=15000))):
            req = dict(REQ, **other)
            self.assertEqual(list(self.run_turn(echo, req)), [("done", req)])
        self.assertEqual(list(self.run_turn(echo, default_budget=1000)), [("done", REQ)])
        self.assertEqual(list(self.run_turn(echo, key=None))[0][1]["reasoning_budget_tokens"], policy.THOUGHT_BUDGET)

    def test_defaults_across_apis_without_identity(self):
        def echo(req):
            self.assertFalse(self.gate.active)
            yield "done", req
        for req in (dict(stream=True, prompt_cache_key="shared", reasoning={"effort": "xhigh"}),
                    dict(stream=False, reasoning_effort="high", parallel_tool_calls=True),
                    dict(stream=True, thinking={"type": "adaptive"}, tool_choice={"type": "auto"})):
            for tools, force, thinking, budget in ((TOOLS, None, True, policy.THOUGHT_BUDGET),
                                                   (None, None, True, policy.TEXT_BUDGET),
                                                   (TOOLS, "forced", True, None),
                                                   (TOOLS, None, False, None)):
                with self.subTest(req=req, force=force, thinking=thinking, tools=bool(tools)):
                    out = list(self.gate.run(echo, req, tools, force, thinking, None, threading.Event(), None))
                    self.assertEqual(out[0][1].get("reasoning_budget_tokens"), budget)
                    self.assertNotIn("reasoning_budget_tokens", req)

    def test_scope_restores_state_even_on_error(self):
        tok = Tok()
        svc = Desktop(MockEngine(tok, "", batch=3), tok, Qwen4Template(), dialect=Qwen4())
        ctx = svc.request_ctx
        with svc.request_scope(REQ, responses_body=b"synthetic turn"):
            self.assertTrue(ctx.serial)
            self.assertEqual(ctx.response_digest, KEY)
            with self.assertRaises(ValueError), svc.request_scope(dict(tool_choice="none")):
                self.assertFalse(ctx.serial)
                self.assertTrue(ctx.no_tools)
                self.assertIsNone(ctx.response_digest)
                raise ValueError("fixture")
            self.assertEqual(ctx.response_digest, KEY)
        self.assertIsNone(ctx.response_digest)
        self.assertFalse(ctx.serial)

    def test_adjacent_only(self):
        first = ("event", Event("reasoning", "a"))
        last = ("event", Event("tool_args", "XYZ"))
        pieces = [first, ("event", Event("reasoning", "中")), ("event", Event("reasoning", "b"))]
        tail = [last, ("ping", None), ("event", Event("content", "123")), ("done", {"finish": "stop"})]
        grouped = list(policy.group_reasoning(pieces + tail, clock=lambda: 0))
        self.assertIs(grouped[0][1], first[1])
        self.assertEqual(grouped[1][1].text, "中b")
        self.assertEqual(grouped[2:], tail)
        self.assertEqual(list(policy.group_reasoning(pieces, iter([0, .06, .12]).__next__)), pieces)
        self.assertEqual(len(list(policy.group_reasoning([first] * 34, lambda: 0))), 4)
        def generate(req):
            yield from pieces + tail
        self.assertEqual(list(self.run_turn(generate, dict(REQ, _logprobs=0))), pieces + tail)
        self.assertEqual(list(self.run_turn(generate, dict(REQ, stream=False))), pieces + tail)
        self.assertEqual(list(self.run_turn(generate, dict(stream=True), key=None)), grouped)

    def test_retry_waits_and_other_turn_runs(self):
        first = live()
        first.state = "thinking"
        def echo(req):
            yield "done", req["reasoning_budget_tokens"]
        gen = self.run_turn(echo, current=first)
        self.assertEqual(next(gen)[1], policy.THOUGHT_BUDGET)
        with ThreadPoolExecutor(2) as pool:
            waiter = pool.submit(list, self.run_turn(echo))
            try:
                self.assertTrue(first.answer_now.wait(2))
                self.assertFalse(waiter.done())
                other = pool.submit(list, self.run_turn(echo, key=b"a" * 32))
                self.assertEqual(other.result(2)[0][1], policy.THOUGHT_BUDGET)
            finally:
                gen.close()
            self.assertEqual(waiter.result(2), [("done", policy.RETRY_BUDGET)])
        self.assertFalse(self.gate.active)

    def test_cancel_waiter_and_protect_answer(self):
        for phase, req in (("answering", REQ), ("thinking", dict(REQ, reasoning_budget=-1))):
            first, cancel = live(), threading.Event()
            first.state = phase
            entered = threading.Event()
            def generate(request):
                yield "done", None
            gen = self.run_turn(generate, req, current=first)
            next(gen)
            wait = self.gate.changed.wait
            def waiting(timeout):
                entered.set()
                return wait(timeout)
            with patch.object(self.gate.changed, "wait", waiting), ThreadPoolExecutor(1) as pool:
                attempt = pool.submit(list, self.run_turn(generate, req, cancel=cancel))
                try:
                    self.assertTrue(entered.wait(2))
                    self.assertFalse(first.answer_now.is_set())
                    cancel.set()
                    self.assertEqual(attempt.result(2), [])
                finally:
                    gen.close()
            self.assertFalse(self.gate.active)

    def test_error_releases_owner(self):
        def fail(_):
            yield "ping", None
            raise ValueError("fixture")
        with self.assertRaisesRegex(ValueError, "fixture"):
            list(self.run_turn(fail))
        self.assertFalse(self.gate.active)

    def test_tool_after_budget(self):
        tok = Tok()
        engine = MockEngine(tok, ["abc " * 1200, CALL], batch=3)
        svc = Desktop(engine, tok, Qwen4Template(), dialect=Qwen4())
        tools = [EXEC, *TOOLS]
        with svc.request_scope(REQ, responses_body=b"synthetic turn"), patch.object(policy, "THOUGHT_BUDGET", 64):
            ids, thinking, n = svc.prepare([dict(role="user", content="Look up AZ7.")], tools,
                                           dict(reasoning_effort="xhigh"), 2048)
            self.assertIn(guidance([EXEC]), tok.decode(ids))
            out = list(svc.run(ids, thinking, tools, n, REQ, threading.Event(), live=live()))
        calls = [ev.call for k, ev in out if k == "event" and ev.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("lookup", {"key": "AZ7"})])
        self.assertEqual(out[-1][1]["finish"], "stop")
        self.assertEqual(len(engine.requests), 2)
        self.assertEqual(engine.requests[0][1]["reasoning_budget_tokens"], 64)
        self.assertFalse(svc.serial_turns.active)

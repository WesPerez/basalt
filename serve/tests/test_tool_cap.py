"""A length cap can end inside a tool call before its argument stream closes."""
import itertools
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer


class ToolCap(unittest.TestCase):
    def test_cut_tool_neither_executes_nor_leaks_into_the_answer(self):
        call = ("<tool_call>\n<function=lookup>\n<parameter=term>\n"
                "abcdefghijklmnop\n</parameter>\n</function>\n</tool_call>")
        tools = [{"name": "lookup", "parameters": {"properties": {"term": {"type": "string"}}}}]
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        for stream, first in itertools.product((True, False), (True, False)):
            with self.subTest(stream=stream, first=first):
                tok = ByteTokenizer()
                reply = ("answer\n" if first else call + "\n") + call
                svc = Service(MockEngine(tok, [reply], max_context=200000), tok, template)
                events = list(svc.run(tok.encode("hi"), False, tools, len(reply) - 40, {},
                                      threading.Event(), stream_tools=stream))
                self.assertEqual([v["finish"] for k, v in events if k == "done"], ["length"])
                text = "".join(v.text or "" for k, v in events if k == "event" and v.kind == "content")
                calls = [v.call.name for k, v in events if k == "event" and v.kind == "tool_call"]
                self.assertEqual(text.strip(), "answer" if first else "")
                self.assertEqual(calls, [] if first else ["lookup"])

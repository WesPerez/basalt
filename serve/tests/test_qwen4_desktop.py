"""Desktop policy tests with the native Qwen4 encoder, mock engines and synthetic conversations."""
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from serve.api import responses
from serve.engine.mock import MockEngine
from serve.live import LiveRequest
from serve.models import qwen4_reasoning as rg
from serve.models.qwen4 import Qwen4, Qwen4Template
from serve.models.qwen4_desktop import DesktopService as Desktop, NO_TOOLS, EXACT, SERIAL, RESULTS, prompt_messages
from serve.tests.test_qwen4_encoder import Tok, bpe

FILL = "Hmm, hmm — hmm, hmm. Hmm — wait. " * 56
PHRASE = "Let me make the actual call now. I have already decided which file to read. "
LOOP = (PHRASE + "\n\n") * 210
TICKS = chr(96)*3
CALL = "<tool_call>\n<function=lookup>\n<parameter=key>\nAZ7\n</parameter>\n</function>\n</tool_call>"
TOOLS = [dict(name="lookup", description="Read", parameters=dict(type="object", properties={"key":{"type":"string"}}))]


class DrainEngine(MockEngine):
    """Like the batch engine, keep a partial speculative window until its boundary."""
    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        for i, tok in enumerate(super().generate(ids, max_new, sampling, cancel, embeddings, session), 1):
            yield tok
            if stop_soon.is_set() and i % 7 == 0:
                return


class Policy(unittest.TestCase):
    def test_split_and_independent(self):
        for text, expected in ((FILL,'filler'),(LOOP,'passage')):
            for width in (1, 2, 7, 55, len(text)):
                watch = rg.Watch()
                hit = next((v for i in range(0,len(text),width) if (v:=watch.feed(text[i:i+width]))), None)
                self.assertEqual(hit,expected)
                self.assertLessEqual(len(watch.words),2048)

    def test_negative(self):
        for text in ["Hmm. Let me check this briefly.", 'HMM states are hidden. ' * 50,
                     ' '.join('Row %d | a = 7 | b = 7 | c = 7 | e = 7' % i for i in range(1200)),
                     ''.join(f'At index {i}, compute {i*i} and check result {i*17}.\n' for i in range(3000)),
                     ' '.join('section_%d value_%d'% (i,i) for i in range(3600))*2]:
            self.assertIsNone(rg.Watch().feed(text))
            self.assertEqual(rg.clean_text(text),text)

    def test_code(self):
        for fence in [TICKS,'~~~']:
            text = fence+'txt\n'+FILL+LOOP+fence+'\n'
            for width in (1,2,3,8,513):
                w=rg.Watch()
                for i in range(0,len(text),width):
                    self.assertIsNone(w.feed(text[i:i+width]))
                self.assertEqual(w.feed(FILL),'filler')
            self.assertEqual(rg.clean_text(text),text)

    def test_history_scope(self):
        msg=[dict(role=r,content=FILL) for r in ('user','tool','system')]
        msg.append(dict(role='assistant',content=FILL,reasoning_content='A17. '+FILL+'B29.',tool_calls=[{'id':'x'}]))
        msg.append(dict(role='assistant',content='',reasoning_content='Ordinary.'))
        history=rg.clean_history(msg)
        self.assertEqual(msg[:3],history[:3])
        self.assertEqual(history[3]['content'], FILL)
        self.assertIs(history[3]['tool_calls'], msg[3]['tool_calls'])
        self.assertEqual(history[4],msg[4])
        self.assertIn(FILL,msg[3]['reasoning_content'])
        self.assertNotIn('Hmm',history[3]['reasoning_content'])
        self.assertIn('A17',history[3]['reasoning_content'])
        self.assertIn('B29',history[3]['reasoning_content'])
        self.assertEqual(rg.clean_history(msg+[dict(role='user',content='next')])[:-1],history)

    def test_passage_preserves_unique_data(self):
        a='first result 9.\n\n'+LOOP+'final choice 2719.'
        b=rg.clean_text(a)
        self.assertEqual(b.count(PHRASE.strip()),2)
        self.assertTrue(b.startswith('first result 9.'))
        self.assertTrue(b.endswith('final choice 2719.'))

    def test_bounded_cache(self):
        for i in range(300):
            rg.clean_text('private-example-'+str(i)*128)
        self.assertLessEqual(len(rg._plans),256)
        self.assertNotIn('private-example',repr(rg._plans))

    def test_stream_is_unmodified(self):
        events=[('event',SimpleNamespace(kind='reasoning',text=FILL))]
        for kind in ('content','tool_start','tool_args','tool_call'):
            live=LiveRequest('test',None,None)
            stream=[('ping',None),('event',SimpleNamespace(kind=kind,text=LOOP))]+events
            self.assertEqual(list(rg.guarded_events(iter(stream),live)),stream)
            self.assertFalse(live.answer_now.is_set())


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tok()

    def run_turn(self, scripts, tools=None, enabled=True, cap=4096, engine=DrainEngine, think=True):
        mock=engine(self.tok,scripts,batch=3)
        s=Desktop(mock,self.tok,Qwen4Template(),dialect=Qwen4())
        if not enabled:
            s.thinking_loop_tokens=0
        live=LiveRequest('trial',None,None)
        opts={'reasoning_effort':'max'} if think else {'enable_thinking':False}
        ids,thinking,n=s.prepare([dict(role='user',content='Reply.')],tools,opts,cap)
        events=list(s.run(ids,thinking,tools,n,{},threading.Event(),live=live))
        evs=[e for k,e in events if k=='event']
        done=events[-1][1]
        self.assertEqual(events[-1][0],'done')
        self.assertLessEqual(done['completion_tokens'],cap)
        return ''.join(e.text for e in evs if e.kind=='content'),[e.call for e in evs if e.kind=='tool_call'],live.answer_now.is_set(),mock,done

    def test_natural(self):
        for think in (True, False):
            text,calls,hit,mock,done=self.run_turn(('Hmm, check once.</think>' if think else '')+FILL,think=think)
            self.assertFalse(hit)
            self.assertEqual(text,FILL)
            self.assertEqual(len(mock.requests),1)

    def test_soft_and_plain_close(self):
        for engine in (DrainEngine,MockEngine):
            text,calls,hit,mock,done=self.run_turn([FILL+'</think>unexpected','结果为 42。'],engine=engine)
            self.assertTrue(hit)
            self.assertEqual(text,'结果为 42。')
            self.assertEqual(len(mock.requests),2)
            self.assertTrue(self.tok.decode(mock.last_prompt).endswith('</think>'))
            self.assertEqual(done['finish'],'stop')
            self.assertLess(done['reasoning_tokens'], len(self.tok.encode(FILL)))

    def test_tool_after_recovery(self):
        text,calls,hit,mock,done=self.run_turn([FILL+'</think>never',CALL],tools=TOOLS)
        self.assertTrue(hit)
        self.assertEqual([(c.name,c.arguments) for c in calls],[('lookup',{'key':'AZ7'})])
        self.assertEqual(done['finish'],'stop')

    def test_preserve_disabled(self):
        self.assertEqual(self.run_turn(FILL+'</think>OK',enabled=False)[:3],('OK',[],False))

    def test_budget_beats_guard(self):
        text,calls,hit,mock,done=self.run_turn([FILL,'ok'],cap=180)
        self.assertFalse(hit)
        self.assertEqual(text,'ok')
        self.assertLessEqual(done['completion_tokens'],180)

    def test_concurrent(self):
        def run(i):
            want=str(i)
            scripts=[FILL,want] if i%2 else ['Thought.</think>'+want]
            text,_,hit,_,_=self.run_turn(scripts)
            return (text,hit)
        with ThreadPoolExecutor(3) as pool:
            self.assertEqual(list(pool.map(run,range(6))),[(str(i),bool(i%2)) for i in range(6)])

    def test_responses_replay(self):
        msg=responses.input_messages(dict(input=[
            dict(role='user',content='value'),
            dict(type='reasoning',summary=[dict(type='summary_text',text=FILL)]),
            dict(type='function_call',name='lookup',call_id='a',arguments='{"key":"AZ7"}'),
            dict(type='function_call_output',call_id='a',output='result 42')]),late_system=True)
        s=Desktop(MockEngine(self.tok,'ok'),self.tok,Qwen4Template(),dialect=Qwen4())
        ids,_,_=s.prepare(msg,TOOLS,dict(reasoning_effort='max'),1024)
        prompt=self.tok.decode(ids)
        for part in ('xhigh','AZ7','result 42','lookup'):
            self.assertIn(part,prompt)
        self.assertNotIn('Hmm',prompt)


class PromptContinuity(unittest.TestCase):
    def test_full_prefix_in_both_directions(self):
        for first, follow in [('Read the note.', 'Repeat only the label.'), ('Here is data.', 'Read the file.')]:
            tok = bpe()
            engine = MockEngine(tok, '', max_context=262144, batch=3)
            service = Desktop(engine, tok, Qwen4Template(), dialect=Qwen4())
            history = [dict(role='user', content=first + ' red' * 2000)]
            more = history + [dict(role='assistant', content='AB'), dict(role='user', content=follow)]
            for text_path in (False, True):
                engine.takes_text = text_path
                def ids(messages):
                    prompt = service.prepare(messages, None, dict(enable_thinking=False), 32)[0]
                    return prompt.ids() if text_path else prompt
                before, after = ids(history), ids(more)
                self.assertEqual(before, after[:len(before)])
                self.assertIn(NO_TOOLS, tok.decode(before))

    def test_multipart_and_tool_boundaries(self):
        data = [dict(role='user', content=[dict(type='text', text='x' * 2400)] * 2)]
        self.assertEqual(prompt_messages(data, None)[0]['content'], NO_TOOLS)
        self.assertEqual(prompt_messages(data, TOOLS, serial=True)[0]['content'], SERIAL + '\n' + RESULTS)
        self.assertIs(prompt_messages(data, None, force='lookup'), data)
        literal = [dict(role='user', content='x' * 5000 + ' <tool_call>')]
        self.assertIs(prompt_messages(literal, None), literal)
        short = [dict(role='user', content='Reply only OK.')]
        self.assertEqual(prompt_messages(short, None)[0]['content'], EXACT)
        self.assertEqual(prompt_messages(short, None, no_tools=True)[0]['content'], NO_TOOLS + '\n' + EXACT)

    def test_adds_hint_without_mutating_system_parts(self):
        system = [dict(type='text', text='Existing instruction')]
        messages = [dict(role='system', content=system), dict(role='user', content='Continue.')]
        result = prompt_messages(messages, None)
        self.assertEqual(result[0]['content'][-1]['text'], NO_TOOLS)
        self.assertEqual(len(system), 1)
        self.assertIs(result[1], messages[1])

    def test_other_dialect_is_rejected(self):
        tok = Tok()
        with self.assertRaisesRegex(ValueError, 'Qwen4'):
            Desktop(MockEngine(tok, ''), tok, Qwen4Template())

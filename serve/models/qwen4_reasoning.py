"""Qwen4 desktop policy. Only reasoning enters the detector, never output or tool data."""
import re
from array import array
from collections import Counter, OrderedDict, deque
from hashlib import sha256
from threading import Lock

# History and incremental deltas use the same text units regardless of token boundaries.
_UNIT = re.compile(r"[A-Za-z0-9_]+|[^\s]")
_HMM = re.compile(r"\b[Hh]mm+\b")
_FILLER = re.compile(r"(?<![\w./\\'\"@-])[Hh]mm+\b(?![\w/\\(])(?:[,.!?…，。！？]|[ \t]*[—–])?[ \t]*")
_PROTECTED = re.compile(r'(?s)(' + chr(96) + r'{3}.*?(?:' + chr(96) + r'{3}|\Z)|~~~.*?(?:~~~|\Z)|'
                        + chr(96) + r'[^' + chr(96) + r'\n]*' + chr(96) + r'|"[^"\n]*")')
_FENCE = re.compile(chr(96) + r'{3}|~~~')
_PLAIN = re.compile(r"[A-Za-z]{2,}|[\u3400-\u9fff]")
_STRUCT = frozenset('{}[]\\=|<>#$'+chr(96))


def third_share(words, n):
    """Fraction of overlapping n-grams encountered at least twice previously."""
    if len(words) < n:
        return 0.0
    grams = Counter(zip(*(words[k:] for k in range(n))))
    return sum(v - 2 for v in grams.values() if v > 2) / (len(words) - n + 1)


def passage(words):
    # A draft and one copy do not count. Avoid code, data tables and lists.
    if sum(w in _STRUCT or w[0].isdigit() for w in words) > len(words) // 24:
        return False
    if sum(bool(_PLAIN.fullmatch(w)) for w in words) < len(words) // 3:
        return False
    if third_share(words, 16) >= .40:
        return True
    return words.count('hmm') >= len(words) * .05 and third_share(words, 8) >= .36


class Watch:
    """One request, bounded state. The native answer-now path finishes any pending window."""
    def __init__(self):
        self.words = deque(maxlen=2048)
        self.units = 0
        self.pending = ''
        self.fence = None
        self.short = self.long = False

    def _add(self, w):
        self.words.append(w)
        self.units += 1
        if self.units < 256 or self.units % 64:
            return
        last = list(self.words)[-256:]
        dense = (last.count('hmm') >= 46 and sum(w in _STRUCT for w in last) <= 5
                 and third_share(last, 4) >= .16)
        if dense and self.short:
            return 'filler'
        self.short = dense
        if self.units >= 2048 and self.units % 512 == 0:
            repeated = passage(list(self.words))
            if self.long and repeated:
                return 'passage'
            self.long = repeated

    def feed(self, piece):
        # Hold incomplete words and split fences between arbitrary streaming chunks.
        s = self.pending + piece
        self.pending = ''
        pos = 0
        while pos < len(s):
            match = _FENCE.search(s, pos)
            end = match.start() if match else len(s)
            if not match and s[-1] in ('~', chr(96)):
                end -= 1
                if end > pos and s[end - 1] == s[-1]:
                    end -= 1
                self.pending = s[end:]
            if not self.fence:
                for m in _UNIT.finditer(s, pos, end):
                    word = m[0]
                    if m.end() == len(s) and word.isascii() and (word[-1].isalnum() or word[-1] == '_'):
                        self.pending = word[-128:]
                        return
                    kind = self._add('hmm' if _HMM.fullmatch(word) else word)
                    if kind:
                        return kind
            if not match:
                return
            if self.fence is None or self.fence == match[0]:
                self.fence = None if self.fence else match[0]
                self.words.clear()
                self.short = self.long = False
                self.units = 0
            pos = match.end()


def guarded_events(stream, live):
    watch = Watch()
    for kind, item in stream:
        if kind == 'event' and watch is not None:
            if item.kind != 'reasoning' or live.answer_now.is_set():
                watch = None
            elif item.text:
                why = watch.feed(item.text)
                if why:
                    live.answer_now.set()
                    print(f'[reasoning] answer-now {why} units={watch.units}', flush=True)
                    watch = None
        yield kind, item


def _cuts(part, offset):
    if len(part) < 96:
        return
    # Only dense interjections. Keep other words, numbers, and the visible reply.
    hits = len(_HMM.findall(part))
    if hits >= 24 and (hits * 20 >= len(part) or hits >= 96):
        words = _UNIT.findall(part)
        if hits >= .10 * len(words) and third_share(words, 4) >= .08:
            for line in part.splitlines(keepends=True):
                if (not _STRUCT.intersection(line) and not line.lstrip().startswith(('//', '-- ', '/*'))
                        and _HMM.search(line)):
                    for m in _FILLER.finditer(line):
                        yield offset + m.start(), offset + m.end()
                offset += len(line)
            return
    if len(part) < 3000:
        return
    # Keep first and second occurrences. Suppress only identical repeated prose
    # paragraphs in a confirmed long loop. Never discard a novel ending.
    chunks = re.split(r'(\n[ \t]*\n+)', part)
    if len(chunks) < 9:
        return
    paras = [p.strip() for p in chunks[::2]]
    if max(Counter(paras).values()) < 4:
        return
    if Watch().feed(part) != 'passage':
        return
    seen = Counter()
    for i, p in enumerate(paras):
        seen[p] += 1
        end = offset + sum(map(len, chunks[i*2:i*2+2]))
        if (seen[p] > 2 and len(p) >= 12 and not _STRUCT.intersection(p)
                and not any(c.isdigit() for c in p) and p[-1] in '.?!。？！'):
            yield offset, end
        offset = end


# Bounded cache of edit coordinates only. Never retain plaintext between requests.
_plans = OrderedDict()
_lock = Lock()


def _plan(text):
    key = sha256(text.encode('utf-8', 'surrogatepass')).digest()
    with _lock:
        if key in _plans:
            _plans.move_to_end(key)
            return _plans[key]
    spans = array('I')
    start = 0
    for match in _PROTECTED.finditer(text):
        if match.start() > start:
            for pair in _cuts(text[start:match.start()], start):
                spans.extend(pair)
        start = match.end()
    for pair in _cuts(text[start:], start):
        spans.extend(pair)
    if len(spans) <= 16384:
        with _lock:
            _plans[key] = spans
            while len(_plans) > 256:
                _plans.popitem(last=False)
    return spans


def clean_text(text):
    # The same old turn always renders identically across subsequent tool calls.
    if len(text) < 96:
        return text
    spans = _plan(text)
    if not spans:
        return text
    result = []
    pos = 0
    it = iter(spans)
    for start, end in zip(it, it):
        result.append(text[pos:start])
        pos = end
    result.append(text[pos:])
    return ''.join(result)


def clean_history(messages):
    result = messages
    changed = saved = 0
    for i, msg in enumerate(messages):
        raw = msg.get('reasoning_content')
        if msg.get('role') != 'assistant' or not isinstance(raw, str):
            continue
        clean = clean_text(raw)
        if raw != clean:
            if result is messages:
                result = list(messages)
            result[i] = dict(msg, reasoning_content=clean)
            saved += len(raw) - len(clean)
            changed += 1
    if changed:
        print(f'[reasoning] history turns={changed} removed_chars={saved}', flush=True)
    return result

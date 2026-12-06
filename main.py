#!/usr/bin/env python3
import argparse
import codecs
import csv
import glob
import hashlib
import html
import json
import math
import mimetypes
import os
import re
import stat
import sys
import time
import unicodedata
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
VERSION = '4.0.0'
STOP = set('the and of to in a is for on with by at this that are be was were an it as from or but not what all when we your can there their will up other about out then them these so some would into has been its'.split())
EXT = set('txt csv json xml html htm md rst py js java c cpp h hpp cs php rb go rs ts css sql sh bash zsh yaml yml toml ini cfg conf log'.split())


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return n


def entropy(counts):
    total = sum(counts.values())
    return -sum((n / total * math.log2(n / total) for n in counts.values())) if total else 0.0


def encoding_for(sample, forced):
    if forced:
        return codecs.lookup(forced).name
    for bom, name in [
        (codecs.BOM_UTF32_LE, 'utf-32'),
        (codecs.BOM_UTF32_BE, 'utf-32'),
        (codecs.BOM_UTF8, 'utf-8-sig'),
        (codecs.BOM_UTF16_LE, 'utf-16'),
        (codecs.BOM_UTF16_BE, 'utf-16')
    ]:
        if sample.startswith(bom):
            return name
    try:
        codecs.getincrementaldecoder('utf-8')().decode(sample, final=False)
        return 'utf-8'
    except UnicodeError:
        return 'cp1252'


class Vocabulary:

    def __init__(self, limit):
        self.limit = limit
        self.counts = Counter()
        self.omitted = 0

    def add(self, key, count=1):
        if key in self.counts or len(self.counts) < self.limit:
            self.counts[key] += count
        else:
            self.omitted += count

    def top(self, n):
        return self.counts.most_common(n)


class Analyzer:

    def __init__(self, path, args, stop):
        self.path = path
        self.args = args
        self.stop = stop
        self.words = Vocabulary(args.max_words)
        self.chars = Counter()
        self.grams = {n: Vocabulary(args.max_words) for n in range(2, args.ngrams + 1)}
        self.history = deque(maxlen=args.ngrams)
        self.digest = hashlib.sha256()
        self.data = dict(
            file=str(path),
            lines=0,
            words=0,
            chars=0,
            bytes=0,
            longest_line=0,
            blank_lines=0,
            paragraphs=0,
            sentences=0,
            replacements=0,
            controls=0,
            format_chars=0,
            trailing_whitespace=0,
            tabs=0,
            error=None
        )
        self.endings = Counter()
        self.lengths = Counter()
        self.line_length = 0
        self.line_nonblank = False
        self.in_paragraph = False
        self.trailing = False
        self.pending_cr = False
        self.token = ''
        self.token_overflow = False
        self.previous = ''
        self.started = time.monotonic()
        self.profile = TextProfile()
        self.extra = ExtendedProfile()

    def flush_token(self):
        if not self.token and (not self.token_overflow):
            return
        self.data['words'] += 1
        if self.token_overflow:
            self.words.omitted += 1
            self.history.clear()
        else:
            word = unicodedata.normalize('NFC', self.token.rstrip("'’-")).casefold()
            if word and word not in self.stop:
                self.words.add(word)
                self.history.append(word)
                for n, vocab in self.grams.items():
                    if len(self.history) >= n:
                        vocab.add(' '.join(list(self.history)[-n:]))
            else:
                self.history.clear()
        self.token = ''
        self.token_overflow = False

    def finish_line(self, ending):
        d = self.data
        d['lines'] += 1
        d['longest_line'] = max(d['longest_line'], self.line_length)
        self.lengths[str(min(self.line_length // 40, 10) * 40)] += 1
        if not self.line_nonblank:
            d['blank_lines'] += 1
            self.in_paragraph = False
        elif not self.in_paragraph:
            d['paragraphs'] += 1
            self.in_paragraph = True
        d['trailing_whitespace'] += int(self.trailing)
        self.endings[ending] += 1
        self.line_length = 0
        self.line_nonblank = False
        self.trailing = False

    def feed(self, text):
        d = self.data
        d['chars'] += len(text)
        self.chars.update(text)
        self.profile.feed(text)
        self.extra.feed(text)
        for c in text:
            category = unicodedata.category(c)
            d['replacements'] += c == '�'
            d['controls'] += category == 'Cc' and c not in '\r\n\t'
            d['format_chars'] += category == 'Cf'
            d['tabs'] += c == '\t'
            if self.pending_cr:
                self.pending_cr = False
                if c == '\n':
                    self.finish_line('CRLF')
                    continue
                self.finish_line('CR')
            if c in '\r\n':
                self.flush_token()
                if c == '\r':
                    self.pending_cr = True
                else:
                    self.finish_line('LF')
                self.previous = c
                continue
            self.line_length += 1
            self.line_nonblank |= not c.isspace()
            self.trailing = c in ' \t'
            if c.isalnum() or c == '_' or (category.startswith('M') and self.token) or (c in "'’-" and self.token and (self.previous not in "'’-")):
                if len(self.token) < self.args.max_token:
                    self.token += c
                else:
                    self.token_overflow = True
            else:
                self.flush_token()
            if c in '.!?' and self.previous not in '.!?':
                d['sentences'] += 1
            self.previous = c

    def run(self):
        d = self.data
        try:
            with self.path.open('rb') as stream:
                sample = stream.read(65536)
                d['encoding'] = encoding_for(sample, self.args.encoding)
                decoder = codecs.getincrementaldecoder(d['encoding'])(errors=self.args.decode_errors)
                while sample:
                    d['bytes'] += len(sample)
                    self.digest.update(sample)
                    self.feed(decoder.decode(sample, final=False))
                    sample = stream.read(65536)
                self.feed(decoder.decode(b'', final=True))
            self.flush_token()
            if self.pending_cr:
                self.finish_line('CR')
            elif self.line_length:
                self.finish_line('EOF')
        except (OSError, UnicodeError, LookupError) as exc:
            d['error'] = str(exc)
        d.update(
            sha256=self.digest.hexdigest(),
            vocabulary=len(self.words.counts),
            omitted_tokens=self.words.omitted,
            word_freq=self.words.top(self.args.top_words),
            character_entropy=entropy(self.chars),
            token_entropy=entropy(self.words.counts),
            hapax=sum((n == 1 for n in self.words.counts.values())),
            lexical_diversity=len(self.words.counts) / max(1,
                sum(self.words.counts.values()) + self.words.omitted),
            line_endings=dict(self.endings),
            line_length_buckets=dict(self.lengths),
            ngrams={n: v.top(self.args.top_words) for n, v in self.grams.items()},
            ngram_omissions={n: v.omitted for n, v in self.grams.items()},
            seconds=time.monotonic() - self.started
        )
        d.update(self.profile.finish())
        d.update(self.extra.finish())
        d.update(lexical_metrics(self.words.counts, self.words.omitted))
        return self


def discover(args):
    seen = set()
    for pattern in args.files:
        paths = glob.iglob(pattern, recursive=args.recursive)
        for match in paths:
            path = Path(match)
            candidates = path.rglob('*') if path.is_dir() and args.recursive else (path,)
            for p in candidates:
                try:
                    s = p.stat()
                    if not stat.S_ISREG(s.st_mode) or p.is_symlink():
                        continue
                    key = (s.st_dev, s.st_ino)
                    if key in seen:
                        continue
                    mime = mimetypes.guess_type(p)[0] or ''
                    accepted = mime.startswith('text/')
                    if not args.strict_mime:
                        accepted |= p.suffix.lower().lstrip('.') in EXT
                        if not accepted:
                            with p.open('rb') as f:
                                sample = f.read(4096)
                            accepted = not sample or sample.startswith((codecs.BOM_UTF16_LE,
                                codecs.BOM_UTF16_BE,
                                codecs.BOM_UTF8)) or (b'\x00' not in sample and sum((b >= 32 or b in (9,
                                10,
                                13) for b in sample)) / len(sample) > 0.85)
                    if accepted:
                        seen.add(key)
                        yield p
                except OSError as exc:
                    print(f'{p}: {exc}', file=sys.stderr)


def analyze_all(args, stop):
    corpus = Vocabulary(args.max_words)
    rows = []
    vectors = []
    paths = iter(discover(args))
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        pending = deque()
        for _ in range(args.threads * 2):
            p = next(paths, None)
            if p is not None:
                pending.append(pool.submit(Analyzer(p, args, stop).run))
        while pending:
            result = pending.popleft().result()
            d = result.data
            rows.append(d)
            if not d['error']:
                for word, count in result.words.counts.items():
                    corpus.add(word, count)
                corpus.omitted += result.words.omitted
                if args.similarity and len(vectors) < args.similarity_limit:
                    vectors.append((d['file'], dict(result.words.top(args.vector_size))))
            if args.progress:
                print(
                    f'\rProcessed {len(rows):,} files',
                    end='',
                    file=sys.stderr,
                    flush=True
                )
            p = next(paths, None)
            if p is not None:
                pending.append(pool.submit(Analyzer(p, args, stop).run))
    if args.progress:
        print(file=sys.stderr)
    return (rows, corpus, vectors)


def similarities(vectors, limit):
    import heapq
    heap = []
    df = Counter((word for _, v in vectors for word in v))
    weighted = [(p,
        {w: n * (1 + math.log((1 + len(vectors)) / (1 + df[w]))) for w,
        n in v.items()}) for p,
        v in vectors]
    norms = [math.sqrt(sum((n * n for n in v.values()))) for _, v in weighted]
    for i, (p, a) in enumerate(weighted):
        for j in range(i + 1, len(weighted)):
            q, b = weighted[j]
            common = a.keys() & b.keys()
            cosine = sum((a[w] * b[w] for w in common)) / (norms[i] * norms[j]) if norms[i] * norms[j] else 0
            jac = len(common) / max(1, len(a.keys() | b.keys()))
            item = (cosine, jac, p, q)
            if len(heap) < limit:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    return [dict(cosine=c,
        jaccard=j,
        first=p,
        second=q) for c,
        j,
        p,
        q in sorted(heap,
        reverse=True)]


def safe(value):
    return ''.join(c if c.isprintable() else ascii(c)[1:-1] for c in str(value))


def export(report, args):
    path = Path(f'{args.output_file}.{args.output}')
    with path.open('x', encoding='utf-8', newline='') as f:
        if args.output == 'json':
            json.dump(report, f, ensure_ascii=False, indent=2)
        elif args.output == 'csv':
            fields = [
                'file',
                'lines',
                'words',
                'chars',
                'bytes',
                'longest_line',
                'encoding',
                'error',
                'sha256',
                'vocabulary',
                'omitted_tokens',
                'character_entropy'
            ]
            writer = csv.writer(f)
            writer.writerow(fields + [x for i in range(args.top_words) for x in (f'word_{i + 1}',
                f'count_{i + 1}')] if args.words else fields)
            for d in report['results']:
                row = [d.get(k, '') for k in fields]
                if args.words:
                    row += [x for pair in d['word_freq'] for x in pair] + [''] * (2 * (args.top_words - len(d['word_freq'])))
                writer.writerow(row)
        else:
            payload = json.dumps(report, ensure_ascii=False, indent=2)
            if args.output == 'html':
                f.write('<!doctype html><meta charset="utf-8"><title>Word Work</title><style>body{background:#101820;color:#dce7ed;font:15px monospace;padding:2rem}pre{white-space:pre-wrap}</style><h1>Word Work 4.0</h1><pre>' + html.escape(payload) + '</pre>')
            else:
                f.write('# Word Work 4.0\n\n' + '\n'.join(('    ' + line for line in payload.splitlines())) + '\n')
    print(f'Saved {safe(path)}', file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description='Word Work: Linux text and corpus intelligence',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('files', nargs='*')
    p.add_argument('--self-test', action='store_true')
    for flag in (
        'progress',
        'words',
        'recursive',
        'exclude-stopwords',
        'strict-mime',
        'individual',
        'similarity',
        'no-color',
        'quiet'
    ):
        p.add_argument('--' + flag, action='store_true')
    p.add_argument('--top-words', type=positive, default=10)
    p.add_argument(
        '--threads',
        type=positive,
        default=min(2, os.cpu_count() or 1)
    )
    p.add_argument('--encoding')
    p.add_argument(
        '--decode-errors',
        choices=['strict', 'replace'],
        default='replace'
    )
    p.add_argument('--output', choices=['json', 'csv', 'md', 'html'])
    p.add_argument('--output-file', default='wc_analysis_results')
    p.add_argument('--sort-by', choices=[
        'lines',
        'words',
        'chars',
        'bytes',
        'longest_line'
    ])
    p.add_argument('--stopwords-file', type=Path)
    p.add_argument('--max-words', type=positive, default=50000)
    p.add_argument('--max-token', type=positive, default=4096)
    p.add_argument(
        '--ngrams',
        type=int,
        choices=[1, 2, 3],
        default=1
    )
    p.add_argument(
        '--similarity-limit',
        type=positive,
        default=100
    )
    p.add_argument(
        '--vector-size',
        type=positive,
        default=1000
    )
    p.add_argument(
        '--version',
        action='version',
        version=VERSION
    )
    p.add_argument('--width', type=positive, default=88)
    p.add_argument('--details', action='store_true')
    p.add_argument('--snapshot-compare', type=Path)
    p.add_argument('--inspect-source', action='store_true')
    p.add_argument('--find', help='Literal text search in a second pass')
    p.add_argument('--ignore-case', action='store_true')
    p.add_argument('--match-limit', type=positive, default=20)
    p.add_argument('--fail-long-line', type=positive)
    p.add_argument('--fail-controls', action='store_true')
    p.add_argument('--fail-incomplete', action='store_true')
    p.add_argument('--fail-mixed-endings', action='store_true')
    args = p.parse_args()
    if args.find == '':
        p.error('--find must not be empty')
    if args.self_test:
        return self_test()
    if not args.files:
        p.error("provide files or --self-test")
    stop = set()
    if args.exclude_stopwords:
        stop = {s.strip().casefold() for s in args.stopwords_file.read_text(encoding='utf-8').splitlines() if s.strip()} if args.stopwords_file else STOP
    start = time.monotonic()
    rows, corpus, vectors = analyze_all(args, stop)
    if not rows:
        print('No readable text files found', file=sys.stderr)
        return 1
    rows.sort(key=lambda d: d[args.sort_by] if args.sort_by else d['file'],
        reverse=bool(args.sort_by))
    good = [d for d in rows if not d['error']]
    totals = {k: sum((d[k] for d in good)) for k in (
        'lines',
        'words',
        'chars',
        'bytes',
        'blank_lines',
        'paragraphs',
        'sentences',
        'replacements',
        'controls',
        'format_chars'
    )}
    elapsed = time.monotonic() - start
    report = dict(
        version=VERSION,
        files=len(rows),
        errors=len(rows) - len(good),
        totals=totals,
        seconds=elapsed,
        throughput_mib=totals['bytes'] / max(elapsed, 1e-09) / 1048576,
        vocabulary=len(corpus.counts),
        omitted_tokens=corpus.omitted,
        word_freq=corpus.top(args.top_words),
        similarity=similarities(vectors, args.top_words) if args.similarity else [],
        similarity_files=len(vectors),
        results=rows
    )
    enrich_report(report)
    extend_corpus(report)
    report['statistics'] = CorpusStatistics(report).build()
    if args.snapshot_compare:
        with args.snapshot_compare.open(encoding='utf-8') as stream:
            previous = json.load(stream)
        report['snapshot_details'] = SnapshotDiff(previous, report).build()
        report['changes'] = {key: report['snapshot_details'][key] for key in ('added', 'removed', 'changed')}
    if args.inspect_source:
        report['source_inspection'] = inspect_sources(report)
    if args.find is not None:
        report['query'] = run_query(report, args)
    report['policy_findings'] = QualityPolicy(args).evaluate(report)
    report['validation'] = ReportValidation(report).run()
    if not args.quiet:
        pretty_render(report, args)
    if args.output:
        export(report, args)
    if not report['validation']['valid']:
        return 1
    if report['errors'] or any(row.get('error') for row in report.get('query', {}).get('results', [])):
        return 1
    return 2 if report['policy_findings'] else 0


class TextProfile:

    def __init__(self):
        self.categories = Counter()
        self.scripts = Counter()
        self.bidi = Counter()
        self.whitespace = Counter()
        self.punctuation = Counter()
        self.anomalies = Counter()
        self.digits = Counter()
        self.line_sizes = Counter()
        self.indents = Counter()
        self.line_size = 0
        self.indent = 0
        self.leading = True
        self.pending_cr = False
        self.has_tab = False
        self.has_space = False
        self.mixed_indent = 0
        self.upper = 0
        self.lower = 0
        self.letters = 0
        self.ascii = 0
        self.total = 0
        self.max_run = 0
        self.run = 0
        self.previous = None
        self.samples = []
        self.reference_counts = Counter()

    def close_line(self):
        self.line_sizes[min(self.line_size // 20, 50) * 20] += 1
        self.indents[min(self.indent, 128)] += 1
        self.mixed_indent += int(self.has_tab and self.has_space)
        self.line_size = 0
        self.indent = 0
        self.leading = True
        self.has_tab = False
        self.has_space = False

    def feed(self, text):
        for char in text:
            self.total += 1
            if anomaly_type(char, unicodedata.category(char)):
                self.reference_counts[ord(char)] += 1
            category = unicodedata.category(char)
            self.categories[category] += 1
            self.bidi[unicodedata.bidirectional(char) or 'unknown'] += 1
            self.ascii += int(char.isascii())
            self.upper += int(char.isupper())
            self.lower += int(char.islower())
            if char.isalpha():
                self.letters += 1
                name = unicodedata.name(char, 'UNKNOWN')
                self.scripts[name.split()[0]] += 1
            if char.isspace():
                self.whitespace[unicodedata.name(char, repr(char))] += 1
            if category.startswith('P'):
                self.punctuation[char] += 1
            if char.isdecimal():
                self.digits[str(unicodedata.decimal(char))] += 1
            anomaly = anomaly_type(char, category)
            if anomaly:
                self.anomalies[anomaly] += 1
                if len(self.samples) < 20:
                    self.samples.append(dict(offset=self.total - 1,
                        codepoint=f'U+{ord(char):04X}',
                        kind=anomaly))
            self.run = self.run + 1 if char == self.previous else 1
            self.max_run = max(self.max_run, self.run)
            self.previous = char
            if self.pending_cr:
                self.pending_cr = False
                if char == '\n':
                    continue
            if char in '\r\n':
                self.close_line()
                self.pending_cr = char == '\r'
                continue
            self.line_size += 1
            if self.leading:
                if char in ' \t':
                    self.indent += 1 if char == ' ' else 4
                    self.has_tab |= char == '\t'
                    self.has_space |= char == ' '
                else:
                    self.leading = False

    def finish(self):
        if self.line_size:
            self.close_line()
        return dict(
            unicode_categories=dict(self.categories),
            script_name_prefixes=dict(self.scripts),
            bidi_classes=dict(self.bidi),
            whitespace_profile=dict(self.whitespace),
            punctuation_profile=dict(self.punctuation),
            digit_profile=dict(self.digits),
            anomalies=dict(self.anomalies),
            anomaly_samples=self.samples,
            reference_characters=[dict(codepoint=f"U+{n:04X}",
                name=unicodedata.name(chr(n),
                'UNKNOWN'),
                category=unicodedata.category(chr(n)),
                bidi=unicodedata.bidirectional(chr(n)),
                count=count) for n,
                count in self.reference_counts.most_common()],
            indentation=dict(self.indents),
            line_histogram=dict(self.line_sizes),
            mixed_indentation=self.mixed_indent,
            ascii_ratio=self.ascii / max(1, self.total),
            uppercase_ratio=self.upper / max(1, self.letters),
            lowercase_ratio=self.lower / max(1, self.letters),
            longest_character_run=self.max_run
        )


def anomaly_type(char, category):
    if char == '�':
        return 'replacement character'
    if char in '\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069':
        return 'bidirectional control'
    if category == 'Cf':
        return 'format character'
    if category == 'Cc' and char not in '\r\n\t':
        return 'control character'
    if category == 'Co':
        return 'private use'
    if category == 'Cn':
        return 'unassigned codepoint'
    return None


def lexical_metrics(counts, omitted):
    total = sum(counts.values())
    unique = len(counts)
    lengths = Counter()
    for word, count in counts.items():
        lengths[len(word)] += count
    hapax = sum((count == 1 for count in counts.values()))
    dis = sum((count == 2 for count in counts.values()))
    return dict(
        tracked_tokens=total,
        frequency_complete=not omitted,
        mean_token_length=sum((n * c for n, c in lengths.items())) / max(1, total),
        token_length_histogram=dict(lengths),
        dislegomena=dis,
        hapax_ratio=hapax / max(1, unique),
        root_ttr=unique / math.sqrt(max(1, total)),
        simpson_diversity=1 - sum((n * (n - 1) for n in counts.values())) / max(1,
            total * (total - 1)) if total else 0,
        top_token_share=max(counts.values(), default=0) / max(1, total)
    )


def enrich_report(report):
    good = [row for row in report['results'] if not row['error']]
    for key in (
        'unicode_categories',
        'script_name_prefixes',
        'bidi_classes',
        'whitespace_profile',
        'punctuation_profile',
        'digit_profile',
        'anomalies',
        'indentation',
        'line_histogram',
        'token_length_histogram'
    ):
        merged = Counter()
        for row in good:
            merged.update(row[key])
        report[key] = dict(merged)
    hashes = {}
    for row in good:
        hashes.setdefault(row['sha256'], []).append(row['file'])
    report['duplicate_groups'] = [paths for paths in hashes.values() if len(paths) > 1]
    report['incomplete_frequency_files'] = sum((not row['frequency_complete'] for row in good))
    report['encoding_distribution'] = dict(Counter((row['encoding'] for row in good)))
    report['extension_distribution'] = dict(Counter((Path(row['file']).suffix or '(none)' for row in good)))
    report['mean_line_length'] = report['totals']['chars'] / max(1, report['totals']['lines'])
    report['mixed_ending_files'] = sum((len(set(row['line_endings']) - {'EOF'}) > 1 for row in good))


class Terminal:

    def __init__(self, args):
        import shutil
        self.width = max(48, min(args.width, shutil.get_terminal_size((88, 24)).columns))
        self.color = sys.stdout.isatty() and (not args.no_color) and ('NO_COLOR' not in os.environ)

    def paint(self, value, code='36'):
        return f'\x1b[{code}m{value}\x1b[0m' if self.color else str(value)

    def section(self, name):
        print('\n' + self.paint(name, '1;36'))
        print(self.paint('─' * self.width, '90'))

    def metric(self, label, value):
        print(f"  {label:<30} {self.paint(safe(value), '1;37')}")

    def distribution(self, values, limit=10):
        items = sorted(values.items(), key=lambda item: (-item[1], str(item[0])))[:limit]
        maximum = max((value for _, value in items), default=1)
        width = max(8, self.width - 40)
        for label, value in items:
            count = round(width * value / max(1, maximum))
            bar = self.paint('█' * count, '36') + self.paint('░' * (width - count), '90')
            print(f'  {pad_text(label, 24)} {bar} {value:>10,}')


def pretty_render(report, args):
    t = Terminal(args)
    t.section('WORD WORK / ' + VERSION + '  ·  CORPUS INTELLIGENCE')
    t.metric('Files / errors', f"{report['files']:,} / {report['errors']:,}")
    t.metric('Elapsed / throughput',
        f"{report['seconds']:.3f}s / {report['throughput_mib']:.2f} MiB/s")
    for key, value in report['totals'].items():
        t.metric(key.replace('_', ' ').title(), f'{value:,}')
    render_overview(t, report)
    t.section('FILE INVENTORY')
    for row in report['results']:
        print(t.paint(safe(row['file']), '1;37'))
        if row['error']:
            print(t.paint(safe(row['error']), '31'))
            continue
        print(f"  {row['lines']:,} lines  ·  {row['words']:,} tokens  ·  {row['bytes']:,} bytes  ·  {row['encoding']}")
        if args.individual:
            t.metric('SHA-256', row['sha256'])
            t.metric('Character entropy', f"{row['character_entropy']:.3f} bits")
            t.metric('Mean token length', f"{row['mean_token_length']:.2f}")
            t.metric('Vocabulary', f"{row['vocabulary']:,}")
            t.metric('Frequency complete', str(row['frequency_complete']))
            if args.words:
                t.distribution(dict(row['word_freq']), args.top_words)
            for n, grams in row['ngrams'].items():
                t.section(f'{n}-GRAMS')
                t.distribution(dict(grams), args.top_words)
    t.section('CORPUS PROFILE')
    t.metric('Tracked vocabulary', f"{report['vocabulary']:,}")
    t.metric('Omitted tokens', f"{report['omitted_tokens']:,}")
    t.metric('Incomplete frequency files', report['incomplete_frequency_files'])
    t.metric('Mixed line endings', report['mixed_ending_files'])
    t.metric('Duplicate content groups', len(report['duplicate_groups']))
    if args.words:
        t.section('TOKEN FREQUENCIES')
        t.distribution(dict(report['word_freq']), args.top_words)
    if args.details:
        render_extended(t, report, args)
        render_statistics(t, report, args)
        render_group_inventory(t, report, args)
        for key in (
            'encoding_distribution',
            'extension_distribution',
            'unicode_categories',
            'script_name_prefixes',
            'bidi_classes',
            'whitespace_profile',
            'punctuation_profile',
            'digit_profile',
            'anomalies',
            'indentation',
            'line_histogram',
            'token_length_histogram'
        ):
            t.section(key.replace('_', ' ').upper())
            t.distribution(report[key], args.top_words)
        for group in report['duplicate_groups']:
            t.section('IDENTICAL CONTENT')
            for path in group:
                print('  ' + safe(path))
    if args.similarity:
        t.section('TF-IDF COSINE / JACCARD')
        for pair in report['similarity']:
            print(f"  {pair['cosine']:.3f} / {pair['jaccard']:.3f}  {safe(pair['first'])} ↔ {safe(pair['second'])}")
    if 'changes' in report:
        t.section('SNAPSHOT CHANGES')
        for kind, paths in report['changes'].items():
            t.metric(kind.title(), len(paths))
            for path in paths:
                print('  ' + safe(path))
    if 'snapshot_details' in report and args.details:
        render_snapshot_details(t, report)
    render_validation(t, report)
    if 'source_inspection' in report:
        render_sources(t, report)
    if 'query' in report:
        render_query(t, report)
    if report['policy_findings']:
        render_policy(t, report)
    print(t.paint('\nANALYSIS COMPLETE', '1;36'))


class RunningStats:
    def __init__(self):
        self.count = 0
        self.total = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.minimum = None
        self.maximum = None

    def add(self, value):
        self.count += 1
        self.total += value
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def result(self):
        return {
            'count': self.count,
            'total': self.total,
            'mean': self.mean,
            'minimum': self.minimum,
            'maximum': self.maximum,
            'variance': self.m2 / max(1, self.count),
            'standard_deviation': math.sqrt(max(0, self.m2 / max(1, self.count))),
        }


class ExtendedProfile:
    def __init__(self):
        self.line_stats = RunningStats()
        self.word_stats = RunningStats()
        self.sentence_stats = RunningStats()
        self.paragraph_stats = RunningStats()
        self.line_length = 0
        self.line_words = 0
        self.paragraph_lines = 0
        self.sentence_words = 0
        self.word_length = 0
        self.word = ''
        self.word_ascii = True
        self.syllables = 0
        self.english_words = 0
        self.long_words = 0
        self.pending_cr = False
        self.nonblank = False
        self.previous = ''
        self.line_classes = Counter()
        self.word_classes = Counter()
        self.character_classes = Counter()
        self.line_widths = Counter()
        self.line_prefix = ''
        self.max_prefix = 256
        self.trailing = 0
        self.trailing_total = 0
        self.max_trailing = 0
        self.long_line_samples = []
        self.line_number = 0
        self.blank_run = 0
        self.max_blank_run = 0
        self.visible_width = 0
        self.max_visible_width = 0

    def finish_word(self):
        if not self.word_length:
            return
        self.word_stats.add(self.word_length)
        self.line_words += 1
        self.sentence_words += 1
        if self.word_length >= 7:
            self.long_words += 1
        if self.word_ascii and self.word_length == len(self.word) and self.word.isalpha():
            self.english_words += 1
            self.syllables += estimate_syllables(self.word)
        if self.word_length == len(self.word):
            self.word_classes[classify_word(self.word)] += 1
        else:
            self.word_classes['oversized'] += 1
        self.word_length = 0
        self.word = ''
        self.word_ascii = True

    def finish_sentence(self):
        if self.sentence_words:
            self.sentence_stats.add(self.sentence_words)
            self.sentence_words = 0

    def finish_paragraph(self):
        if self.paragraph_lines:
            self.paragraph_stats.add(self.paragraph_lines)
            self.paragraph_lines = 0

    def finish_line(self):
        self.finish_word()
        self.line_number += 1
        self.line_stats.add(self.line_length)
        self.line_classes[classify_line(self.line_prefix, self.nonblank)] += 1
        self.line_widths[width_bucket(self.visible_width)] += 1
        self.max_visible_width = max(self.max_visible_width, self.visible_width)
        self.trailing_total += self.trailing
        self.max_trailing = max(self.max_trailing, self.trailing)
        if self.line_length > 120 and len(self.long_line_samples) < 20:
            self.long_line_samples.append({'line': self.line_number, 'length': self.line_length})
        if self.nonblank:
            self.paragraph_lines += 1
            self.blank_run = 0
        else:
            self.finish_paragraph()
            self.blank_run += 1
            self.max_blank_run = max(self.max_blank_run, self.blank_run)
        self.line_length = 0
        self.line_words = 0
        self.nonblank = False
        self.line_prefix = ''
        self.trailing = 0
        self.visible_width = 0

    def feed(self, text):
        for char in text:
            self.character_classes[classify_character(char)] += 1
            if self.pending_cr:
                self.pending_cr = False
                if char == '\n':
                    continue
            if char in '\r\n':
                self.finish_line()
                self.pending_cr = char == '\r'
                continue
            self.line_length += 1
            self.nonblank |= not char.isspace()
            self.trailing = self.trailing + 1 if char in ' \t' else 0
            self.visible_width += display_columns(char, self.visible_width)
            if len(self.line_prefix) < self.max_prefix:
                self.line_prefix += char
            if char.isalnum() or char == '_':
                self.word_length += 1
                self.word_ascii &= char.isascii()
                if len(self.word) < 256:
                    self.word += char
            else:
                self.finish_word()
            if char in '.!?' and self.previous not in '.!?':
                self.finish_sentence()
            self.previous = char

    def finish(self):
        self.finish_word()
        if self.line_length:
            self.finish_line()
        self.finish_sentence()
        self.finish_paragraph()
        return {
            'extended': {
                'line_statistics': self.line_stats.result(),
                'word_statistics': self.word_stats.result(),
                'sentence_statistics': self.sentence_stats.result(),
                'paragraph_statistics': self.paragraph_stats.result(),
                'line_classes': dict(self.line_classes),
                'word_classes': dict(self.word_classes),
                'character_classes': dict(self.character_classes),
                'display_width_distribution': dict(self.line_widths),
                'maximum_display_width': self.max_visible_width,
                'trailing_whitespace_characters': self.trailing_total,
                'maximum_trailing_whitespace': self.max_trailing,
                'long_line_samples': self.long_line_samples,
                'maximum_blank_run': self.max_blank_run,
                'readability': readability(self),
            }
        }


def estimate_syllables(word):
    word = word.lower()
    groups = len(re.findall(r'[aeiouy]+', word))
    if word.endswith('e') and groups > 1 and not word.endswith('le'):
        groups -= 1
    return max(1, groups)


def readability(profile):
    words = profile.word_stats.count
    sentences = profile.sentence_stats.count
    coverage = profile.english_words / max(1, words)
    if not words or not sentences or coverage < 0.9:
        return {'available': False, 'ascii_alphabetic_coverage': coverage}
    per_sentence = words / sentences
    per_word = profile.syllables / max(1, profile.english_words)
    return {
        'available': True,
        'ascii_alphabetic_coverage': coverage,
        'flesch_reading_ease_estimate': 206.835 - 1.015 * per_sentence - 84.6 * per_word,
        'flesch_kincaid_grade_estimate': 0.39 * per_sentence + 11.8 * per_word - 15.59,
        'syllables_per_ascii_word': per_word,
        'long_word_share': profile.long_words / words,
    }


def classify_word(word):
    if word.isdecimal():
        return 'decimal'
    if word.isupper():
        return 'uppercase'
    if word.islower():
        return 'lowercase'
    if word.istitle():
        return 'titlecase'
    if '_' in word:
        return 'underscore identifier'
    if any(char.isdigit() for char in word):
        return 'alphanumeric'
    return 'mixed case'


def classify_character(char):
    if char in '\r\n':
        return 'line ending'
    if char.isspace():
        return 'whitespace'
    if char.isalpha():
        return 'letter'
    if char.isdecimal():
        return 'decimal'
    category = unicodedata.category(char)
    return {'P': 'punctuation',
        'S': 'symbol',
        'M': 'mark',
        'C': 'other/control'}.get(category[0],
        'other')


def classify_line(prefix, nonblank):
    if not nonblank:
        return 'blank'
    text = prefix.lstrip()
    if text.startswith(('#', '//', '--', '/*')):
        return 'comment-like'
    if text.startswith(('{', '}', '[', ']')):
        return 'structured-data-like'
    if re.match(r'^\d{4}-\d{2}-\d{2}', text):
        return 'timestamp-like'
    if prefix.startswith((' ', '\t')):
        return 'indented'
    return 'ordinary'


def display_columns(char, current):
    if char == '\t':
        return 8 - current % 8
    if unicodedata.category(char).startswith(('M', 'C')):
        return 0
    return 2 if unicodedata.east_asian_width(char) in ('W', 'F') else 1


def width_bucket(width):
    for threshold in (0, 40, 80, 120, 160, 240, 500, 1000):
        if width <= threshold:
            return str(threshold)
    return '1000+'


def extend_corpus(report):
    good = [row for row in report['results'] if not row['error']]
    result = {}
    for key in (
        'line_classes',
        'word_classes',
        'character_classes',
        'display_width_distribution'
    ):
        merged = Counter()
        for row in good:
            merged.update(row['extended'][key])
        result[key] = dict(merged)
    for key in ('trailing_whitespace_characters',):
        result[key] = sum(row['extended'][key] for row in good)
    for key in (
        'maximum_display_width',
        'maximum_blank_run',
        'maximum_trailing_whitespace'
    ):
        result[key] = max((row['extended'][key] for row in good), default=0)
    report['extended'] = result


def render_extended(terminal, report, args):
    terminal.section('TEXT STRUCTURE / INTEGRITY')
    for key, value in report['extended'].items():
        if isinstance(value, dict):
            terminal.section(key.replace('_', ' ').upper())
            terminal.distribution(value, args.top_words)
        else:
            terminal.metric(key.replace('_', ' ').title(), f'{value:,}')
    if args.individual:
        for row in report['results']:
            if row['error']:
                continue
            terminal.section('STRUCTURE · ' + safe(row['file']))
            for key in ('line_statistics',
                'word_statistics',
                'sentence_statistics',
                'paragraph_statistics'):
                stats = row['extended'][key]
                terminal.metric(key.replace('_',
                    ' ').title(),
                    f"mean {stats['mean']:.2f} / SD {stats['standard_deviation']:.2f}")
            reading = row['extended']['readability']
            if reading['available']:
                terminal.metric('Flesch estimate (English)',
                    f"{reading['flesch_reading_ease_estimate']:.2f}")
            for sample in row['extended']['long_line_samples']:
                terminal.metric('Long line', f"{sample['line']}: {sample['length']} characters")


class CorpusStatistics:
    def __init__(self, report):
        self.report = report
        self.rows = [row for row in report['results'] if not row['error']]

    def numeric_summary(self, key):
        values = sorted(row[key] for row in self.rows)
        stats = RunningStats()
        for value in values:
            stats.add(value)
        result = stats.result()
        result['median'] = quantile(values, 0.5)
        result['p90'] = quantile(values, 0.9)
        result['p95'] = quantile(values, 0.95)
        result['p99'] = quantile(values, 0.99)
        return result

    def ranked(self, key, limit):
        ordered = sorted(
            self.rows,
            key=lambda row: (-row[key], row['file']),
        )
        return [
            {'file': row['file'], 'value': row[key]}
            for row in ordered[:limit]
        ]

    def grouped(self, key):
        groups = {}
        for row in self.rows:
            group = str(key(row))
            if group not in groups:
                groups[group] = {
                    'files': 0,
                    'bytes': 0,
                    'words': 0,
                    'lines': 0,
                    'chars': 0,
                    'errors': 0,
                }
            target = groups[group]
            target['files'] += 1
            for field in ('bytes', 'words', 'lines', 'chars'):
                target[field] += row[field]
        return groups

    def integrity(self):
        counts = Counter()
        for row in self.rows:
            if row['replacements']:
                counts['replacement characters'] += 1
            if row['controls']:
                counts['control characters'] += 1
            if row['format_chars']:
                counts['format characters'] += 1
            if row['mixed_indentation']:
                counts['mixed indentation'] += 1
            if row['trailing_whitespace']:
                counts['trailing whitespace'] += 1
            if len(set(row['line_endings']) - {'EOF'}) > 1:
                counts['mixed line endings'] += 1
            if row['longest_line'] > 120:
                counts['long lines'] += 1
            if not row['frequency_complete']:
                counts['truncated vocabulary'] += 1
        return dict(counts)

    def duplicate_summary(self):
        groups = {}
        for row in self.rows:
            groups.setdefault(row['sha256'], []).append(row)
        result = []
        for digest, rows in groups.items():
            if len(rows) < 2:
                continue
            result.append({
                'sha256': digest,
                'files': [row['file'] for row in rows],
                'copies': len(rows),
                'logical_redundant_bytes': sum(row['bytes'] for row in rows[1:]),
            })
        return sorted(result, key=lambda group: -group['logical_redundant_bytes'])

    def build(self):
        fields = (
            'bytes',
            'lines',
            'words',
            'chars',
            'longest_line',
            'character_entropy',
            'token_entropy',
            'vocabulary',
        )
        return {
            'numeric': {key: self.numeric_summary(key) for key in fields},
            'rankings': {key: self.ranked(key, 10) for key in fields},
            'by_directory': self.grouped(lambda row: Path(row['file']).parent),
            'by_extension': self.grouped(lambda row: Path(row['file']).suffix or '(none)'),
            'by_encoding': self.grouped(lambda row: row['encoding']),
            'integrity_files': self.integrity(),
            'duplicate_details': self.duplicate_summary(),
        }


def quantile(values, probability):
    if not values:
        return None
    index = (len(values) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    fraction = index - lower
    return values[lower] + (values[upper] - values[lower]) * fraction


def human_bytes(value):
    amount = float(value)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'):
        if abs(amount) < 1024 or unit == 'PiB':
            return f'{amount:,.1f} {unit}'
        amount /= 1024


def display_size(text):
    width = 0
    for char in text:
        width += display_columns(char, width)
    return width


def clip_text(text, width):
    text = safe(text)
    if display_size(text) <= width:
        return text
    result = ''
    columns = 0
    for char in text:
        size = display_columns(char, columns)
        if columns + size > width - 1:
            break
        result += char
        columns += size
    return result + '…'


def pad_text(text, width, right=False):
    value = clip_text(text, width)
    padding = ' ' * max(0, width - display_size(value))
    return padding + value if right else value + padding


class ReportTable:
    def __init__(self, terminal, columns):
        self.terminal = terminal
        self.columns = columns

    def line(self, values):
        cells = []
        for value, (_, width, right) in zip(values, self.columns):
            cells.append(pad_text(str(value), width, right))
        return '  '.join(cells)

    def show(self, rows):
        header = self.line([column[0] for column in self.columns])
        print(self.terminal.paint(header, '1;36'))
        print(self.terminal.paint('─' * min(self.terminal.width, display_size(header)), '90'))
        for row in rows:
            print(self.line(row))


def render_statistics(terminal, report, args):
    stats = report['statistics']
    terminal.section('CORPUS STATISTICS')
    width = max(12, terminal.width - 44)
    table = ReportTable(terminal, [
        ('METRIC', width, False),
        ('MEAN', 12, True),
        ('MEDIAN', 12, True),
        ('P95', 12, True),
    ])
    rows = []
    for key, summary in stats['numeric'].items():
        rows.append((
            key.replace('_', ' '),
            f"{summary['mean']:,.2f}",
            f"{summary['median']:,.2f}" if summary['median'] is not None else '-',
            f"{summary['p95']:,.2f}" if summary['p95'] is not None else '-',
        ))
    table.show(rows)
    terminal.section('INTEGRITY / AFFECTED FILES')
    if stats['integrity_files']:
        terminal.distribution(stats['integrity_files'], args.top_words)
    else:
        terminal.metric('Detected indicators', 'None')
    terminal.section('LARGEST FILES')
    for row in stats['rankings']['bytes'][:args.top_words]:
        terminal.metric(human_bytes(row['value']), clip_text(row['file'], max(12, terminal.width - 34)))
    terminal.section('CONTENT REDUNDANCY')
    terminal.metric('Duplicate groups', len(stats['duplicate_details']))
    terminal.metric('Logical redundant bytes', human_bytes(sum(group['logical_redundant_bytes'] for group in stats['duplicate_details'])))


class QueryEngine:
    def __init__(self, expression, ignore_case, limit):
        flags = re.IGNORECASE if ignore_case else 0
        self.pattern = re.compile(re.escape(expression), flags)
        self.limit = limit

    def scan(self, path, encoding):
        matches = []
        count = 0
        skipped = 0
        with open(path, encoding=encoding, errors='replace', newline='') as stream:
            number = 0
            while True:
                line = stream.readline(65537)
                if not line:
                    break
                number += 1
                if len(line) > 65536:
                    skipped += 1
                    while line and not line.endswith(('\n', '\r')):
                        line = stream.readline(65537)
                    continue
                for match in self.pattern.finditer(line):
                    count += 1
                    if len(matches) < self.limit:
                        start = max(0, match.start() - 40)
                        end = min(len(line), match.end() + 40)
                        matches.append({
                            'line': number,
                            'column': match.start() + 1,
                            'context': line[start:end].rstrip('\r\n'),
                        })
        return {
            'matches': count,
            'samples': matches,
            'oversized_lines_skipped': skipped,
        }


def run_query(report, args):
    engine = QueryEngine(args.find, args.ignore_case, args.match_limit)
    results = []
    for row in report['results']:
        if row['error']:
            continue
        try:
            result = engine.scan(row['file'], row['encoding'])
        except (OSError, UnicodeError) as exc:
            result = {'error': str(exc), 'matches': 0, 'samples': []}
        result['file'] = row['file']
        results.append(result)
    return {
        'expression': args.find,
        'matches': sum(row['matches'] for row in results),
        'results': results,
    }


def render_query(terminal, report):
    query = report['query']
    terminal.section('LITERAL SEARCH')
    terminal.metric('Expression', query['expression'])
    terminal.metric('Matches', query['matches'])
    for row in query['results']:
        if row.get('error'):
            terminal.metric(row['file'], row['error'])
            continue
        if not row['matches'] and not row['oversized_lines_skipped']:
            continue
        print(terminal.paint(safe(row['file']), '1;37'))
        terminal.metric('Matches', row['matches'])
        terminal.metric('Oversized lines skipped', row['oversized_lines_skipped'])
        for match in row['samples']:
            location = f"{match['line']}:{match['column']}"
            context = clip_text(match['context'], max(20, terminal.width - 18))
            print(f'  {location:>12}  {context}')


class QualityPolicy:
    def __init__(self, args):
        self.max_line = args.fail_long_line
        self.controls = args.fail_controls
        self.incomplete = args.fail_incomplete
        self.mixed = args.fail_mixed_endings

    def inspect(self, row):
        findings = []
        if row['error']:
            return findings
        if self.max_line and row['longest_line'] > self.max_line:
            findings.append({
                'rule': 'line-length',
                'observed': row['longest_line'],
                'limit': self.max_line,
            })
        if self.controls and row['controls']:
            findings.append({
                'rule': 'control-characters',
                'observed': row['controls'],
                'limit': 0,
            })
        if self.incomplete and not row['frequency_complete']:
            findings.append({
                'rule': 'incomplete-vocabulary',
                'observed': row['omitted_tokens'],
                'limit': 0,
            })
        endings = len(set(row['line_endings']) - {'EOF'})
        if self.mixed and endings > 1:
            findings.append({
                'rule': 'mixed-line-endings',
                'observed': endings,
                'limit': 1,
            })
        for finding in findings:
            finding['file'] = row['file']
        return findings

    def evaluate(self, report):
        findings = []
        for row in report['results']:
            findings.extend(self.inspect(row))
        return findings


def render_policy(terminal, report):
    terminal.section('QUALITY POLICY')
    findings = report['policy_findings']
    terminal.metric('Violations', len(findings))
    for finding in findings:
        print(terminal.paint(safe(finding['file']), '1;37'))
        terminal.metric(finding['rule'], f"{finding['observed']} / limit {finding['limit']}")


class RegressionSuite:
    def __init__(self):
        self.passed = 0
        self.failures = []

    def check(self, name, actual, expected):
        if actual == expected:
            self.passed += 1
        else:
            self.failures.append((name, actual, expected))

    def run(self):
        import tempfile
        from types import SimpleNamespace
        self.check('empty entropy', entropy(Counter()), 0.0)
        self.check('binary entropy', entropy(Counter(a=1, b=1)), 1.0)
        self.check('median', quantile([1, 2, 3, 4], 0.5), 2.5)
        self.check('empty quantile', quantile([], 0.5), None)
        self.check('wide glyph', display_size('界'), 2)
        self.check('combining mark', display_size('e\u0301'), 1)
        self.check('clip width', display_size(clip_text('abcdefgh', 4)), 4)
        vocab = Vocabulary(1)
        vocab.add('first')
        vocab.add('second')
        vocab.add('first')
        self.check('saturation retains existing', vocab.counts['first'], 2)
        self.check('saturation omission', vocab.omitted, 1)
        stats = RunningStats()
        for value in (1, 2, 3):
            stats.add(value)
        self.check('running mean', stats.result()['mean'], 2.0)
        self.check('running variance', stats.result()['variance'], 2 / 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.txt'
            args = SimpleNamespace(
                max_words=100,
                ngrams=3,
                max_token=4096,
                encoding=None,
                decode_errors='strict',
                top_words=10,
            )
            path.write_bytes(b'alpha beta\r\nalpha\n\nend')
            row = Analyzer(path, args, set()).run().data
            self.check('mixed endings', row['line_endings'], {'CRLF': 1, 'LF': 2, 'EOF': 1})
            self.check('paragraphs', row['paragraphs'], 2)
            self.check('token frequency', dict(row['word_freq'])['alpha'], 2)
            self.check('extended lines', row['extended']['line_statistics']['count'], 4)
            self.check('literal query', QueryEngine('alpha', False, 1).scan(path, 'utf-8')['matches'], 2)
            self.check('query sample bound', len(QueryEngine('alpha', False, 1).scan(path, 'utf-8')['samples']), 1)
            path.write_bytes(('a' * 65535 + 'é\n').encode())
            row = Analyzer(path, args, set()).run().data
            self.check('chunk boundary decoding', row['error'], None)
            self.check('oversized token omission', row['omitted_tokens'], 1)
            self.check('oversized query line skipped', QueryEngine('a', False, 1).scan(path, 'utf-8')['oversized_lines_skipped'], 1)
            path.write_bytes('Lithuanian: žodis\r\n'.encode('utf-16'))
            row = Analyzer(path, args, set()).run().data
            self.check('BOM detection', row['encoding'], 'utf-16')
            self.check('UTF16 lines', row['lines'], 1)
        return self


class SourceInspector:
    def __init__(self, path, encoding, limit=2 * 1024 * 1024):
        self.path = Path(path)
        self.encoding = encoding
        self.limit = limit

    def read(self):
        with self.path.open('rb') as stream:
            raw = stream.read(self.limit + 1)
        if len(raw) > self.limit:
            return None
        return raw.decode(self.encoding, errors='strict')

    def inspect(self):
        suffix = self.path.suffix.lower()
        if suffix not in ('.py', '.json', '.csv', '.toml', '.xml', '.ini', '.md'):
            return None
        try:
            text = self.read()
            if text is None:
                return {'kind': suffix, 'status': 'size limit exceeded'}
            handlers = {
                '.py': self.python,
                '.json': self.json,
                '.csv': self.csv,
                '.toml': self.toml,
                '.xml': self.xml,
                '.ini': self.ini,
                '.md': self.markdown,
            }
            result = handlers[suffix](text)
            result['kind'] = suffix
            result['status'] = 'ok'
            return result
        except (ValueError, OSError, SyntaxError, UnicodeError, LookupError) as exc:
            return {'kind': suffix, 'status': 'error', 'error': str(exc)}

    def python(self, text):
        import ast
        import tokenize
        import io
        tree = ast.parse(text)
        nodes = Counter(type(node).__name__ for node in ast.walk(tree))
        functions = []
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append({
                    'name': node.name,
                    'line': node.lineno,
                    'lines': node.end_lineno - node.lineno + 1,
                    'arguments': len(node.args.args) + len(node.args.posonlyargs) + len(node.args.kwonlyargs),
                })
            elif isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add('.' * node.level + (node.module or ''))
        tokens = Counter()
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            tokens[tokenize.tok_name[token.type]] += 1
        return {
            'ast_nodes': dict(nodes),
            'token_types': dict(tokens),
            'functions': len(functions),
            'classes': nodes['ClassDef'],
            'imports': sorted(imports),
            'largest_functions': sorted(functions, key=lambda item: -item['lines'])[:20],
        }

    def json(self, text):
        data = json.loads(text)
        return self.structure(data)

    def structure(self, data):
        types = Counter()
        keys = Counter()
        max_depth = 0
        max_collection = 0
        pending = [(data, 0)]
        while pending:
            value, depth = pending.pop()
            max_depth = max(max_depth, depth)
            types[type(value).__name__] += 1
            if isinstance(value, dict):
                keys.update(value.keys())
                max_collection = max(max_collection, len(value))
                pending.extend((child, depth + 1) for child in value.values())
            elif isinstance(value, list):
                max_collection = max(max_collection, len(value))
                pending.extend((child, depth + 1) for child in value)
        return {
            'value_types': dict(types),
            'maximum_depth': max_depth,
            'maximum_collection_size': max_collection,
            'common_keys': keys.most_common(20),
        }

    def csv(self, text):
        import io
        widths = Counter()
        empty = 0
        cells = 0
        records = 0
        for row in csv.reader(io.StringIO(text, newline=''), strict=True):
            records += 1
            widths[len(row)] += 1
            cells += len(row)
            empty += sum(not value for value in row)
        return {
            'records': records,
            'cells': cells,
            'empty_cells': empty,
            'column_counts': dict(widths),
            'consistent_width': len(widths) <= 1,
        }

    def toml(self, text):
        try:
            import tomllib
        except ImportError:
            return {'parser_available': False}
        return self.structure(tomllib.loads(text))

    def xml(self, text):
        import xml.etree.ElementTree as ET
        if re.search(r'<!\s*(DOCTYPE|ENTITY)', text, re.IGNORECASE):
            return {'parser_available': False, 'reason': 'DTD/entity declarations refused'}
        try:
            root = ET.fromstring(text)
        except ET.ParseError as exc:
            raise ValueError(str(exc)) from exc
        tags = Counter()
        attributes = Counter()
        depth = 0
        pending = [(root, 0)]
        while pending:
            element, level = pending.pop()
            tags[element.tag] += 1
            attributes.update(element.attrib.keys())
            depth = max(depth, level)
            pending.extend((child, level + 1) for child in element)
        return {
            'elements': sum(tags.values()),
            'maximum_depth': depth,
            'tags': tags.most_common(20),
            'attributes': attributes.most_common(20),
        }

    def ini(self, text):
        import configparser
        parser = configparser.ConfigParser(interpolation=None)
        try:
            parser.read_string(text)
        except configparser.Error as exc:
            raise ValueError(str(exc)) from exc
        return {
            'sections': len(parser.sections()),
            'section_keys': {section: len(parser[section]) for section in parser.sections()},
        }

    def markdown(self, text):
        headings = Counter()
        fences = 0
        links = 0
        in_fence = False
        for line in text.splitlines():
            if line.lstrip().startswith('```'):
                fences += 1
                in_fence = not in_fence
            if in_fence:
                continue
            heading = re.match(r'^\s{0,3}(#{1,6})\s+', line)
            if heading:
                headings[len(heading.group(1))] += 1
            links += len(re.findall(r'\[[^\]]+\]\([^)]*\)', line))
        return {
            'heading_levels': dict(headings),
            'fence_markers': fences,
            'unclosed_fence': in_fence,
            'inline_link_estimate': links,
        }


def inspect_sources(report):
    results = []
    for row in report['results']:
        if row['error']:
            continue
        inspector = SourceInspector(row['file'], row['encoding'])
        result = inspector.inspect()
        if result is not None:
            result['file'] = row['file']
            results.append(result)
    return results


def render_sources(terminal, report):
    terminal.section('SOURCE / STRUCTURED DATA')
    for row in report['source_inspection']:
        print(terminal.paint(safe(row['file']), '1;37'))
        for key, value in row.items():
            if key == 'file':
                continue
            if isinstance(value, dict):
                if all(isinstance(item, int) for item in value.values()):
                    terminal.distribution(value)
            elif isinstance(value, list):
                terminal.metric(key.replace('_', ' ').title(), len(value))
            else:
                terminal.metric(key.replace('_', ' ').title(), value)


class SnapshotDiff:
    def __init__(self, before, after):
        self.before = self.index(before)
        self.after = self.index(after)

    @staticmethod
    def index(report):
        return {
            row['file']: row
            for row in report['results']
            if not row.get('error')
        }

    def added(self):
        return sorted(self.after.keys() - self.before.keys())

    def removed(self):
        return sorted(self.before.keys() - self.after.keys())

    def changed(self):
        common = self.before.keys() & self.after.keys()
        return sorted(
            path for path in common
            if self.before[path]['sha256'] != self.after[path]['sha256']
        )

    def deltas(self):
        fields = ('bytes', 'words', 'lines', 'chars', 'vocabulary')
        result = []
        for path in self.changed():
            before = self.before[path]
            after = self.after[path]
            changes = {}
            for field in fields:
                if field in before and field in after:
                    changes[field] = after[field] - before[field]
            result.append({
                'file': path,
                'before_sha256': before['sha256'],
                'after_sha256': after['sha256'],
                'metrics': changes,
            })
        return result

    def possible_moves(self):
        removed = {}
        added = {}
        for path in self.removed():
            removed.setdefault(self.before[path]['sha256'], []).append(path)
        for path in self.added():
            added.setdefault(self.after[path]['sha256'], []).append(path)
        result = []
        for digest in sorted(removed.keys() & added.keys()):
            result.append({
                'sha256': digest,
                'removed_paths': removed[digest],
                'added_paths': added[digest],
            })
        return result

    def build(self):
        return {
            'added': self.added(),
            'removed': self.removed(),
            'changed': self.changed(),
            'metric_deltas': self.deltas(),
            'possible_moves': self.possible_moves(),
        }


def render_snapshot_details(terminal, report):
    details = report['snapshot_details']
    terminal.section('SNAPSHOT METRIC DELTAS')
    for row in details['metric_deltas']:
        print(terminal.paint(safe(row['file']), '1;37'))
        for key, value in row['metrics'].items():
            terminal.metric(key.title(), f'{value:+,}')
    terminal.section('POSSIBLE CONTENT MOVES')
    for group in details['possible_moves']:
        terminal.metric('SHA-256', group['sha256'])
        for path in group['removed_paths']:
            terminal.metric('Previous path', path)
        for path in group['added_paths']:
            terminal.metric('Current path', path)


class ReportValidation:
    def __init__(self, report):
        self.report = report
        self.issues = []

    def check(self, condition, message):
        if not condition:
            self.issues.append(message)

    def inspect_row(self, row):
        if row['error']:
            return
        path = row['file']
        self.check(
            sum(row['line_endings'].values()) == row['lines'],
            f'{path}: line ending total differs from line count',
        )
        self.check(
            row['blank_lines'] <= row['lines'],
            f'{path}: blank line count exceeds line count',
        )
        self.check(
            row['tracked_tokens'] + row['omitted_tokens'] <= row['words'],
            f'{path}: vocabulary token count exceeds total tokens',
        )
        self.check(
            sum(row['unicode_categories'].values()) == row['chars'],
            f'{path}: Unicode category total differs from character count',
        )
        self.check(
            len(row['sha256']) == 64,
            f'{path}: invalid SHA-256 digest length',
        )
        self.check(
            row['extended']['line_statistics']['count'] == row['lines'],
            f'{path}: structural line count differs from primary count',
        )

    def run(self):
        rows = self.report['results']
        self.check(
            len(rows) == self.report['files'],
            'File inventory differs from reported file count',
        )
        good = [row for row in rows if not row['error']]
        for field, value in self.report['totals'].items():
            self.check(
                sum(row[field] for row in good) == value,
                f'Corpus total mismatch: {field}',
            )
        for row in rows:
            self.inspect_row(row)
        return {
            'valid': not self.issues,
            'issues': self.issues,
        }


def render_validation(terminal, report):
    terminal.section('REPORT CONSISTENCY')
    validation = report['validation']
    terminal.metric('Status', 'PASS' if validation['valid'] else 'FAIL')
    for issue in validation['issues']:
        print(terminal.paint(safe(issue), '31'))


def render_overview(terminal, report):
    totals = report['totals']
    files = report['files'] - report['errors']
    terminal.section('ANALYTICAL OVERVIEW')
    metrics = [
        ('Successful files', f'{files:,}'),
        ('Logical input size', human_bytes(totals['bytes'])),
        ('Mean bytes per file', human_bytes(totals['bytes'] / max(1, files))),
        ('Mean tokens per line', f"{totals['words'] / max(1, totals['lines']):.2f}"),
        ('Mean tokens per file', f"{totals['words'] / max(1, files):,.2f}"),
        ('Blank line share', f"{100 * totals['blank_lines'] / max(1, totals['lines']):.2f}%"),
        ('Tracked vocabulary', f"{report['vocabulary']:,}"),
        ('Omitted tokens', f"{report['omitted_tokens']:,}"),
    ]
    for label, value in metrics:
        terminal.metric(label, value)
    terminal.section('TEXT INTEGRITY SUMMARY')
    for key in ('replacements', 'controls', 'format_chars'):
        terminal.metric(key.replace('_', ' ').title(), f'{totals[key]:,}')
    terminal.metric('Mixed ending files', report['mixed_ending_files'])
    terminal.metric('Incomplete frequency files', report['incomplete_frequency_files'])
    terminal.section('ENCODING / FILE COVERAGE')
    terminal.distribution(report['encoding_distribution'])
    terminal.section('FILE TYPES / LOGICAL BYTES')
    distribution = {
        extension: group['bytes']
        for extension, group in report['statistics']['by_extension'].items()
    }
    terminal.distribution(distribution)
    terminal.metric('Distinct extensions', len(distribution))


def render_group_inventory(terminal, report, args):
    terminal.section('DIRECTORY INVENTORY')
    groups = report['statistics']['by_directory']
    ordered = sorted(groups.items(), key=lambda item: -item[1]['bytes'])
    for path, group in ordered[:args.top_words]:
        print(terminal.paint(clip_text(path, terminal.width), '1;37'))
        terminal.metric('Files', f"{group['files']:,}")
        terminal.metric('Logical size', human_bytes(group['bytes']))
        terminal.metric('Tokens', f"{group['words']:,}")
        terminal.metric('Lines', f"{group['lines']:,}")


REGRESSION_CASES = tuple(
    (encoding, text, words, lines)
    for encoding in [
        'utf-8',
        'utf-8-sig',
        'utf-16',
        'utf-32',
        'utf-16-le',
        'utf-16-be',
        'utf-32-le',
        'utf-32-be',
        'cp1252',
        'iso8859-1'
    ]
    for text, words, lines in (
        ('alpha\nbeta\n', 2, 2),
        ('café\nnaïve\n', 2, 2),
        ('one\none\n', 2, 2),
        ('alpha\r\nbeta\r\n', 2, 2),
        ('café\r\nnaïve\r\n', 2, 2),
        ('one\r\none\r\n', 2, 2),
        ('alpha\rbeta\r', 2, 2),
        ('café\rnaïve\r', 2, 2),
        ('one\rone\r', 2, 2),
        ('alpha beta', 2, 1),
        ('café naïve', 2, 1),
        ('one one', 2, 1),
    )
)


def self_test():
    import tempfile
    from types import SimpleNamespace
    failures = []
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'fixture.txt'
        for encoding, text, words, lines in REGRESSION_CASES:
            path.write_bytes(text.encode(encoding))
            args = SimpleNamespace(max_words=100,
                ngrams=2,
                max_token=4096,
                encoding=encoding,
                decode_errors='strict',
                top_words=10)
            result = Analyzer(path, args, set()).run().data
            if result['error'] or result['words'] != words or result['lines'] != lines:
                failures.append((encoding,
                    repr(text),
                    result['error'],
                    result['words'],
                    result['lines']))
    suite = RegressionSuite().run()
    failures.extend(suite.failures)
    print(f"{suite.passed}/{suite.passed + len(suite.failures)} additional checks passed")
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f'{len(REGRESSION_CASES)-len(failures)}/{len(REGRESSION_CASES)} regression cases passed')
    return int(bool(failures))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, LookupError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)

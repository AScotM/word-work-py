# Word Work 4.0

Linux text and corpus intelligence engine. Python 3.9+ (TOML inspection requires 3.11+). Standard library only. GPLv3.

## Usage

```bash
python3 main.py --help
python3 main.py --self-test
python3 main.py main.py --words --individual --details --ngrams 3 --inspect-source
python3 main.py . --recursive --similarity --threads 2 --words
python3 main.py '*.txt' --find kernel --ignore-case --details
python3 main.py '*.txt' --output json --output-file baseline
python3 main.py '*.txt' --snapshot-compare baseline.json --details
python3 main.py '*.txt' --fail-controls --fail-mixed-endings --fail-long-line 120
```

## Architecture

Incremental Unicode decoding, bounded token and vocabulary tracking, SHA-256, bounded concurrent submission, inode deduplication, Unicode category and anomaly analysis, n-grams, TF-IDF and Jaccard similarity. Extended streaming statistics include running means and variances, line and paragraph profiles, display width, whitespace and heuristic readability. Corpus reports include quantiles, directory and extension breakdowns, duplicate groups and consistency checks. Optional source inspection parses Python AST, JSON, CSV, TOML, XML, INI and Markdown structure without executing source. XML DTD/entity declarations are refused. Literal search uses a second pass and bounded samples. Snapshot comparison reports metric deltas and possible content moves. Quality policies return exit status 2 on violations; analysis errors return 1.

ANSI colors are enabled on terminals unless disabled by `--no-color` or `NO_COLOR`. `--width` controls preferred report width. JSON, CSV, Markdown and HTML exports use exclusive creation to avoid overwriting existing files. JSON contains the full report; CSV contains selected per-file metrics.

## Limitations

Token and sentence counts are heuristic. Extended word statistics use simpler token boundaries than primary counts. English readability estimates are not language detection. Unicode name prefixes are not authoritative scripts. Replacement character counts include literal U+FFFD. Vocabulary and similarity may be incomplete when configured limits are reached. Encoding detection is BOM/UTF-8 based with CP1252 fallback; use `--encoding` for other encodings. Per-file metadata and inode identities accumulate in memory. Source inspection reads at most 2 MiB per file; query skips lines exceeding 65,536 characters. Optional second passes may see changes to files since initial scan. Snapshot comparisons require equivalent input scopes. Duplicate logical bytes are not guaranteed reclaimable disk space. No claim of full GNU wc compatibility.

## License

GNU General Public License version 3. See LICENSE.

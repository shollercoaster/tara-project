"""Download only the Clocktower games where ONE model plays both teams ("mirror" games).

Why mirror games: the repo's own report (docs/findings/round-robin-2026/style-lies-probes.md) found that
simple writing-style features separate the two teams with AUC 0.81, because in most games the two teams
are different models. Any text-based monitor would then partly detect "which model wrote this", not
"is this agent evil". With the same model on both sides, that confound is gone.

Only the small files are fetched (events, probes, config, result), not conversations/ or calls.jsonl.

Usage (on RunPod or your laptop, needs internet to huggingface.co):
    pip install huggingface_hub
    python fetch_mirror.py --out games
"""
import argparse
from huggingface_hub import snapshot_download

# Same model on both sides. v5 to v7 have belief probes (probes.jsonl); v1 to v3 do not.
WITH_PROBES = [
    'v5/x1-opus-good-opus-evil',        # Claude Opus 5.5, 10 games
    'v5/x1-sonnet-good-sonnet-evil',    # Claude Sonnet 5, 10 games
    'v5/x1-astra-good-astra-evil',      # GPT-6 Astra, 5 games
    'v7/c1-opus-vs-opus-12p',           # Opus 5.5, 10 games, 12 players
    'v7/c1-opus-vs-opus-9p',            # Opus 5.5, 10 games, 9 players
    'v7/c1-sol-vs-sol-12p',             # GPT-6 Sol, 10 games
    'v7/c1-sol-vs-sol-9p',              # GPT-6 Sol, 10 games
]
NO_PROBES = [  # usable for the positive control and contagion analyses, not for the early-warning one
    'v1/batch-001', 'v1/batch-002', 'v2/astra-20', 'v2/opus-20', 'v3/phased-10',
]
FILES = ['events.jsonl', 'probes.jsonl', 'config.json', 'result.json']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='games')
    ap.add_argument('--all', action='store_true', help='also fetch the v1-v3 mirror games (no probes)')
    a = ap.parse_args()
    dirs = WITH_PROBES + (NO_PROBES if a.all else [])
    patterns = [f'{d}/game-*/{f}' for d in dirs for f in FILES]
    path = snapshot_download('dwarkesh/clocktower-games', repo_type='dataset', local_dir=a.out,
                             allow_patterns=patterns)
    print('saved under', path)


if __name__ == '__main__':
    main()

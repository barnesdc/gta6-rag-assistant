"""Command line: fetch pages, ingest them, ask questions, run the eval.

python -m app.cli fetch            # download wiki pages listed in data/sources.yaml
python -m app.cli ingest           # chunk + embed (Bedrock Titan) + store (Chroma)
python -m app.cli ask "Who is Lucia?"
python -m app.cli eval             # retrieval hit-rate on eval/golden.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from app.config import get_settings


def _pipeline():
    from app.bedrock import BedrockChat, BedrockEmbedder
    from app.rag import RagPipeline
    from app.store import VectorStore

    s = get_settings()
    return RagPipeline(s, BedrockEmbedder(s), BedrockChat(s), VectorStore(s))


def cmd_fetch(args) -> int:
    from app.fetch import fetch_all

    s = get_settings()
    saved = fetch_all(Path(args.sources), s.raw_dir, delay_s=args.delay)
    print(f"Saved {len(saved)} pages to {s.raw_dir}/")
    return 0 if saved else 1


def cmd_ingest(args) -> int:
    from app.documents import load_documents

    s = get_settings()
    docs = load_documents(s.raw_dir)
    if not docs:
        print(f"No .md files in {s.raw_dir}/. Run `python -m app.cli fetch` first.")
        return 1
    rep = _pipeline().ingest(docs)
    print(
        f"added={len(rep.added)} updated={len(rep.updated)} unchanged={len(rep.unchanged)} "
        f"chunks_written={rep.chunks_written} in {rep.seconds}s"
    )
    return 0


def cmd_ask(args) -> int:
    res = _pipeline().ask(args.question, args.k)
    print(res.answer, "\n")
    for c in res.citations:
        print(f"  [{c['n']}] {c['title']} > {c['section']}  ({c['source_url']})")
    print(f"\n{res.latency_ms} ms, tokens: {res.usage}")
    return 0


def cmd_eval(args) -> int:
    from eval.run_eval import run

    report = run(_pipeline(), Path(args.golden), k=args.k)
    print(json.dumps(report["summary"], indent=2))
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="app.cli")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch")
    f.add_argument("--sources", default="data/sources.yaml")
    f.add_argument("--delay", type=float, default=1.0)
    f.set_defaults(fn=cmd_fetch)

    sub.add_parser("ingest").set_defaults(fn=cmd_ingest)

    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("-k", type=int, default=None)
    a.set_defaults(fn=cmd_ask)

    e = sub.add_parser("eval")
    e.add_argument("--golden", default="eval/golden.jsonl")
    e.add_argument("-k", type=int, default=5)
    e.set_defaults(fn=cmd_eval)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

"""Fetch GTA VI pages from MediaWiki sites (gta.wiki, Wikipedia) and save them as markdown.

Uses the standard MediaWiki `action=parse` API, so it works for any MediaWiki-based wiki.
Each page becomes `data/raw/<doc_id>.md` plus a `<doc_id>.meta.json` with source + license.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

USER_AGENT = "gta6-rag-demo/0.1 (personal learning project; https://github.com/barnesdc)"

# Wiki chrome we never want in the index.
DROP_SELECTORS = [
    "table.infobox",
    "table.navbox",
    "div.navbox",
    "div.toc",
    "#toc",
    "sup.reference",
    "span.mw-editsection",
    "div.reflist",
    "ol.references",
    "div.thumb",
    "figure",
    "table.ambox",
    "div.hatnote",
    "style",
    "script",
    "div.gallery",
    "ul.gallery",
]
STOP_SECTIONS = {"references", "see also", "external links", "notes", "navigation", "gallery", "videos"}


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def html_to_markdown(html: str) -> str:
    """Turn parsed wiki HTML into simple markdown: headings, paragraphs and bullets only."""
    soup = BeautifulSoup(html, "html.parser")
    for sel in DROP_SELECTORS:
        for el in soup.select(sel):
            el.decompose()
    lines: list[str] = []
    skipping = False
    for el in soup.find_all(["h2", "h3", "h4", "p", "li"]):
        text = " ".join(el.get_text(" ", strip=True).split())
        text = re.sub(r"\[\s*\d+\s*\]", "", text).strip()  # leftover [1] footnote marks
        if not text:
            continue
        if el.name in ("h2", "h3", "h4"):
            skipping = text.lower() in STOP_SECTIONS
            if not skipping:
                lines.append(f"\n{'#' * int(el.name[1])} {text}\n")
        elif not skipping:
            if el.name == "li" and el.find_parent(["ul", "ol"]) is not None:
                lines.append(f"- {text}")
            else:
                lines.append(f"\n{text}\n")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


def fetch_page(client: httpx.Client, api: str, title: str) -> tuple[str, str]:
    resp = client.get(
        api,
        params={
            "action": "parse",
            "page": title,
            "prop": "text",
            "format": "json",
            "redirects": 1,
            "disableeditsection": 1,
            "formatversion": 2,
        },
    )
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise ValueError(f"{title}: {data['error'].get('info', data['error'])}")
    return data["parse"]["title"], data["parse"]["text"]


def fetch_all(sources_file: Path, raw_dir: Path, delay_s: float = 1.0) -> list[str]:
    cfg = yaml.safe_load(sources_file.read_text("utf-8"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True) as client:
        for site in cfg["sites"]:
            for title in site["pages"]:
                try:
                    real_title, html = fetch_page(client, site["api"], title)
                except Exception as exc:  # keep going: one bad page shouldn't kill the run
                    log.warning("skip %s on %s: %s", title, site["name"], exc)
                    continue
                doc_id = f"{site['prefix']}__{slugify(real_title)}"
                md = f"# {real_title}\n\n" + html_to_markdown(html)
                (raw_dir / f"{doc_id}.md").write_text(md, "utf-8")
                base = site["page_url"].rstrip("/")
                meta = {
                    "title": f"{real_title} ({site['name']})",
                    "source_url": f"{base}/{real_title.replace(' ', '_')}",
                    "fetched_at": datetime.now(UTC).strftime("%Y-%m-%d"),
                    "license": site.get("license", ""),
                }
                (raw_dir / f"{doc_id}.meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
                saved.append(doc_id)
                log.info("saved %s (%d chars)", doc_id, len(md))
                time.sleep(delay_s)  # be polite to volunteer-run wikis
    return saved

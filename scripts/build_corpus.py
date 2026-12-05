#!/usr/bin/env python3
"""Build a contamination-free post-cutoff evaluation corpus for LLM perplexity.

Collects text strictly created AFTER a specified cutoff date (default: 2026-06-01,
post-Gemma 4 release) across three domains:
  1. STEM & Math (`arxiv`): Late-2026 ArXiv .tex sources across CS, Math, Physics, Stats
  2. Code (`code`): Permissive GitHub repositories created after the cutoff date
  3. Prose (`wikipedia`): Newly created English Wikipedia articles verified via first revision

Optionally appends a reference slice from AllenAI's Paloma (`--include-paloma`).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import requests
from rich.console import Console
from rich.table import Table

console = Console()
USER_AGENT = "llm-perplexity-frontier/0.1 (https://github.com/google-deepmind; research evaluation)"


def clean_latex_document(tex: str) -> str:
    """Extract body of a LaTeX file and strip pure comment lines."""
    lines = [
        line for line in tex.splitlines() if not line.lstrip().startswith("%")
    ]
    cleaned = "\n".join(lines)
    begin_match = re.search(r"\\begin\{document\}", cleaned)
    end_match = re.search(r"\\end\{document\}", cleaned)
    if begin_match:
        cleaned = cleaned[begin_match.end() :]
    if end_match:
        cleaned = cleaned[: end_match.start()]
    # Collapse excessive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def extract_tex_from_eprint(payload: bytes) -> str | None:
    """Unpack an ArXiv e-print payload (tar.gz or single .gz .tex file)."""
    # Try tar archive first
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as tar:
            tex_parts: list[str] = []
            for member in tar.getmembers():
                if member.isfile() and member.name.lower().endswith(".tex"):
                    f = tar.extractfile(member)
                    if f is not None:
                        text = f.read().decode("utf-8", errors="ignore")
                        body = clean_latex_document(text)
                        if len(body) > 800:
                            tex_parts.append(body)
            if tex_parts:
                # Pick the longest main .tex file(s)
                tex_parts.sort(key=len, reverse=True)
                return "\n\n".join(tex_parts[:2])
    except tarfile.TarError:
        pass

    # Fallback: single gzipped .tex file
    try:
        decompressed = gzip.decompress(payload).decode("utf-8", errors="ignore")
        if "\\begin{document}" in decompressed or "\\section" in decompressed:
            body = clean_latex_document(decompressed)
            if len(body) > 800:
                return body
    except OSError:
        pass

    return None


def fetch_arxiv_docs(
    cutoff_date: str,
    target_bytes: int,
    max_doc_chars: int = 35_000,
) -> list[dict]:
    """Fetch late-2026 ArXiv papers (.tex sources preferred) across STEM categories."""
    cutoff_compact = cutoff_date.replace("-", "") + "0000"
    categories = ["cs.LG", "math.CO", "physics.comp-ph", "stat.ML"]
    per_cat_target = max(target_bytes // len(categories), 50_000)

    docs: list[dict] = []
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    for cat in categories:
        cat_bytes = 0
        query = f"cat:{cat}+AND+submittedDate:[{cutoff_compact}+TO+202712312359]"
        url = (
            f"https://export.arxiv.org/api/query?search_query={query}"
            f"&sortBy=submittedDate&sortOrder=descending&max_results=25"
        )
        try:
            resp = session.get(url, timeout=30)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except Exception as exc:
            console.print(f"[yellow]ArXiv query warning ({cat}): {exc}[/yellow]")
            continue

        for entry in root.findall("atom:entry", ns):
            if cat_bytes >= per_cat_target:
                break
            raw_id = entry.findtext("atom:id", default="", namespaces=ns)
            published = entry.findtext("atom:published", default="", namespaces=ns)[:10]
            title = " ".join(
                entry.findtext("atom:title", default="", namespaces=ns).split()
            )
            summary = " ".join(
                entry.findtext("atom:summary", default="", namespaces=ns).split()
            )
            if not raw_id or published < cutoff_date:
                continue

            arxiv_id = raw_id.rstrip("/").split("/")[-1]
            eprint_url = f"https://arxiv.org/e-print/{arxiv_id}"
            text = None
            try:
                ep = session.get(eprint_url, timeout=30)
                if ep.status_code == 200:
                    text = extract_tex_from_eprint(ep.content)
            except Exception:
                text = None

            if not text:
                if len(summary) < 400:
                    continue
                text = f"# {title}\n\n{summary}"

            text = text[:max_doc_chars].strip()
            n_bytes = len(text.encode("utf-8"))
            if n_bytes < 1_000:
                continue

            docs.append(
                {
                    "id": f"arxiv:{arxiv_id}",
                    "domain": "arxiv",
                    "subdomain": cat,
                    "created_at": published,
                    "url": raw_id,
                    "utf8_bytes": n_bytes,
                    "text": text,
                }
            )
            cat_bytes += n_bytes
            time.sleep(1.0)  # polite ArXiv rate limiting

    return docs


def fetch_github_code_docs(
    cutoff_date: str,
    target_bytes: int,
    max_doc_chars: int = 30_000,
) -> list[dict]:
    """Fetch source files from permissive GitHub repos created strictly after cutoff_date."""
    languages = [
        ("Python", {".py"}),
        ("Rust", {".rs"}),
        ("TypeScript", {".ts", ".tsx"}),
        ("C++", {".cpp", ".cc", ".hpp", ".h"}),
    ]
    per_lang_target = max(target_bytes // len(languages), 50_000)

    session = requests.Session()
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/vnd.github+json",
    }
    gh_token = os.environ.get("GITHUB_TOKEN")
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"
    session.headers.update(headers)

    docs: list[dict] = []
    for lang, valid_exts in languages:
        lang_bytes = 0
        q = f"language:{lang} created:>{cutoff_date} license:mit stars:>=2 size:20..5000"
        try:
            resp = session.get(
                "https://api.github.com/search/repositories",
                params={"q": q, "sort": "stars", "order": "desc", "per_page": 12},
                timeout=25,
            )
            resp.raise_for_status()
            repos = resp.json().get("items", [])
        except Exception as exc:
            console.print(f"[yellow]GitHub search warning ({lang}): {exc}[/yellow]")
            continue

        for repo in repos:
            if lang_bytes >= per_lang_target:
                break
            full_name = repo["full_name"]
            created_at = repo.get("created_at", "")[:10]
            default_branch = repo.get("default_branch", "main")
            if created_at <= cutoff_date:
                continue

            try:
                tree_resp = session.get(
                    f"https://api.github.com/repos/{full_name}/git/trees/{default_branch}",
                    params={"recursive": "1"},
                    timeout=20,
                )
                if tree_resp.status_code != 200:
                    continue
                tree = tree_resp.json().get("tree", [])
            except Exception:
                continue

            candidates = [
                item
                for item in tree
                if item.get("type") == "blob"
                and Path(item.get("path", "")).suffix in valid_exts
                and 1_500 <= item.get("size", 0) <= 45_000
                and not any(
                    skip in item.get("path", "").lower()
                    for skip in ("vendor/", "node_modules/", "generated", "min.", "pb.")
                )
            ]

            for blob in candidates[:3]:
                if lang_bytes >= per_lang_target:
                    break
                rel_path = blob["path"]
                raw_url = f"https://raw.githubusercontent.com/{full_name}/{default_branch}/{rel_path}"
                try:
                    raw_resp = session.get(raw_url, timeout=20)
                    if raw_resp.status_code != 200:
                        continue
                    code_text = raw_resp.text[:max_doc_chars].strip()
                except Exception:
                    continue

                n_bytes = len(code_text.encode("utf-8"))
                if n_bytes < 1_200:
                    continue

                docs.append(
                    {
                        "id": f"github:{full_name}/{rel_path}",
                        "domain": "code",
                        "subdomain": lang,
                        "created_at": created_at,
                        "url": raw_url,
                        "utf8_bytes": n_bytes,
                        "text": code_text,
                    }
                )
                lang_bytes += n_bytes

            time.sleep(0.5)

    return docs


def fetch_wikipedia_docs(
    cutoff_date: str,
    target_bytes: int,
    min_chars: int = 2_200,
    max_doc_chars: int = 30_000,
) -> list[dict]:
    """Fetch newly created English Wikipedia articles verified to be created after cutoff_date."""
    api_url = "https://en.wikipedia.org/w/api.php"
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    docs: list[dict] = []
    seen_pageids: set[int] = set()
    collected_bytes = 0
    rccontinue: str | None = None

    for _ in range(8):
        if collected_bytes >= target_bytes:
            break
        params: dict[str, str | int] = {
            "action": "query",
            "list": "recentchanges",
            "rctype": "new",
            "rcnamespace": 0,
            "rcshow": "!redirect",
            "rclimit": 50,
            "rcprop": "title|ids|timestamp|sizes",
            "format": "json",
        }
        if rccontinue:
            params["rccontinue"] = rccontinue

        try:
            resp = session.get(api_url, params=params, timeout=25)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            console.print(f"[yellow]Wikipedia query warning: {exc}[/yellow]")
            break

        changes = data.get("query", {}).get("recentchanges", [])
        created_map = {
            c["pageid"]: c.get("timestamp", "")[:10]
            for c in changes
            if c.get("newlen", 0) >= min_chars
            and c.get("timestamp", "")[:10] > cutoff_date
            and c["pageid"] not in seen_pageids
        }
        candidate_ids = list(created_map.keys())

        # Fetch plain-text extracts in batches of 20 (explaintext exlimit max is 20)
        for i in range(0, len(candidate_ids), 20):
            if collected_bytes >= target_bytes:
                break
            batch = candidate_ids[i : i + 20]
            seen_pageids.update(batch)
            time.sleep(0.6)
            try:
                ext_resp = session.get(
                    api_url,
                    params={
                        "action": "query",
                        "pageids": "|".join(map(str, batch)),
                        "prop": "extracts|info",
                        "explaintext": 1,
                        "exlimit": "max",
                        "inprop": "url",
                        "format": "json",
                    },
                    timeout=25,
                )
                ext_resp.raise_for_status()
                pages = ext_resp.json().get("query", {}).get("pages", {})
            except Exception as exc:
                console.print(f"[yellow]Wikipedia extract warning: {exc}[/yellow]")
                continue

            for pid_str, page in pages.items():
                if collected_bytes >= target_bytes:
                    break
                extract = (page.get("extract") or "").strip()
                if len(extract) < min_chars:
                    continue

                first_ts = created_map.get(int(pid_str), "")
                if not first_ts or first_ts <= cutoff_date:
                    continue

                title = page.get("title", "")
                text = f"{title}\n\n{extract}"[:max_doc_chars].strip()
                n_bytes = len(text.encode("utf-8"))

                docs.append(
                    {
                        "id": f"wikipedia:{pid_str}",
                        "domain": "wikipedia",
                        "subdomain": "enwiki_new",
                        "created_at": first_ts,
                        "url": page.get("fullurl", f"https://en.wikipedia.org/?curid={pid_str}"),
                        "utf8_bytes": n_bytes,
                        "text": text,
                    }
                )
                collected_bytes += n_bytes

        time.sleep(0.6)
        rccontinue = data.get("continue", {}).get("rccontinue")
        if not rccontinue:
            break

    return docs


def fetch_paloma_docs(target_bytes: int, max_doc_chars: int = 30_000) -> list[dict]:
    """Stream a reference validation sample from AllenAI's Paloma benchmark."""
    from datasets import load_dataset

    subsets = ["c4_en", "dolma_100_programming_languages", "dolma-v1_5"]
    per_subset = max(target_bytes // len(subsets), 50_000)
    docs: list[dict] = []

    for sub in subsets:
        sub_bytes = 0
        try:
            ds = load_dataset("allenai/paloma", sub, split="val", streaming=True)
            for idx, row in enumerate(ds):
                if sub_bytes >= per_subset:
                    break
                text = (row.get("text") or "")[:max_doc_chars].strip()
                n_bytes = len(text.encode("utf-8"))
                if n_bytes < 1_000:
                    continue
                docs.append(
                    {
                        "id": f"paloma:{sub}:{idx}",
                        "domain": "paloma",
                        "subdomain": sub,
                        "created_at": "pre-cutoff-reference",
                        "url": f"https://huggingface.co/datasets/allenai/paloma/{sub}",
                        "utf8_bytes": n_bytes,
                        "text": text,
                    }
                )
                sub_bytes += n_bytes
        except Exception as exc:
            console.print(f"[yellow]Paloma subset warning ({sub}): {exc}[/yellow]")

    return docs


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def summarize_corpus(docs: list[dict], out_path: Path) -> None:
    table = Table(title=f"Corpus Summary -> {out_path}")
    table.add_column("Domain", style="cyan")
    table.add_column("Documents", justify="right")
    table.add_column("UTF-8 KB", justify="right")
    table.add_column("Min Created Date", justify="center")

    by_domain: dict[str, list[dict]] = {}
    for d in docs:
        by_domain.setdefault(d["domain"], []).append(d)

    total_bytes = 0
    for dom, items in sorted(by_domain.items()):
        dom_bytes = sum(x["utf8_bytes"] for x in items)
        total_bytes += dom_bytes
        min_date = min(x["created_at"] for x in items)
        table.add_row(
            dom,
            str(len(items)),
            f"{dom_bytes / 1024:,.1f}",
            min_date,
        )

    table.add_section()
    table.add_row("TOTAL", str(len(docs)), f"{total_bytes / 1024:,.1f}", "-")
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cutoff-date",
        default="2026-06-01",
        help="Strict minimum creation date YYYY-MM-DD (default: 2026-06-01, post-Gemma 4).",
    )
    parser.add_argument(
        "--target-mb",
        type=float,
        default=3.0,
        help="Approximate total post-cutoff UTF-8 size in MB across ArXiv + Code + Wiki (default: 3.0).",
    )
    parser.add_argument(
        "--include-paloma",
        action="store_true",
        help="Also stream a 1 MB reference split from allenai/paloma.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/corpus.jsonl"),
        help="Output JSONL path.",
    )
    args = parser.parse_args()

    total_bytes = int(args.target_mb * 1_000_000)
    arxiv_budget = int(total_bytes * 0.35)
    code_budget = int(total_bytes * 0.35)
    wiki_budget = int(total_bytes * 0.30)

    console.print(
        f"[bold]Building post-{args.cutoff_date} evaluation corpus (~{args.target_mb:.1f} MB)...[/bold]"
    )

    docs: list[dict] = []
    console.print("1/3 Fetching ArXiv STEM/Math papers...")
    docs.extend(fetch_arxiv_docs(args.cutoff_date, arxiv_budget))

    console.print("2/3 Fetching permissive post-cutoff GitHub code...")
    docs.extend(fetch_github_code_docs(args.cutoff_date, code_budget))

    console.print("3/3 Fetching newly created Wikipedia articles...")
    docs.extend(fetch_wikipedia_docs(args.cutoff_date, wiki_budget))

    if args.include_paloma:
        console.print("+ Streaming reference split from allenai/paloma...")
        docs.extend(fetch_paloma_docs(1_000_000))

    if not docs:
        raise SystemExit("No documents collected. Check network connectivity.")

    write_jsonl(args.output, docs)
    summarize_corpus(docs, args.output)


if __name__ == "__main__":
    main()

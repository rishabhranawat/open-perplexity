#!/usr/bin/env python3
"""Build a contamination-free post-cutoff text corpus (`data/corpus.jsonl`).

Collects documents strictly created after `--cutoff-date` (default: 2026-06-01,
after Gemma 4's release) across three domains:
  - `arxiv`: STEM & math LaTeX sources (`cs.LG`, `math.CO`, `physics.comp-ph`, `stat.ML`)
  - `code`: Permissively licensed (MIT) GitHub source files (`Python`, `Rust`, `TS`, `C++`)
  - `wikipedia`: Newly created English Wikipedia articles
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

import requests
from rich.console import Console
from rich.table import Table

console = Console()
USER_AGENT = "open-perplexity/0.1 (research benchmark)"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

MAX_DOWNLOAD_BYTES = 25_000_000
MAX_MEMBER_BYTES = 4_000_000
MAX_TAR_MEMBERS = 60

SECRET_PATTERNS = [
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"xox[baprs]-[0-9A-Za-z-]{10,}"),
]


def _contains_secret(text: str) -> bool:
    return any(p.search(text) for p in SECRET_PATTERNS)


def _fetch_capped(session: requests.Session, url: str, max_bytes: int = MAX_DOWNLOAD_BYTES, **kwargs) -> bytes | None:
    """Stream an HTTP GET response and abort if body exceeds max_bytes."""
    kwargs.setdefault("timeout", 30)
    with session.get(url, stream=True, **kwargs) as resp:
        if not resp.ok:
            return None
        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65_536):
            total += len(chunk)
            if total > max_bytes:
                return None
            chunks.append(chunk)
        return b"".join(chunks)


def _safe_parse_xml(xml_bytes: bytes) -> ET.Element:
    """Reject DTD / entity declarations before ElementTree parsing."""
    head = xml_bytes[:4096].upper()
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise ValueError("Refusing XML payload containing DOCTYPE or ENTITY declarations")
    return ET.fromstring(xml_bytes)


def _extract_latex_body(raw_bytes: bytes) -> str | None:
    """Extract clean LaTeX document body from an ArXiv e-print archive (tar or gzip)."""
    candidates: list[str] = []

    try:
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tar:
            for idx, member in enumerate(tar):
                if idx >= MAX_TAR_MEMBERS:
                    break
                if (
                    member.isfile()
                    and 0 < member.size <= MAX_MEMBER_BYTES
                    and member.name.lower().endswith(".tex")
                ):
                    handle = tar.extractfile(member)
                    if handle:
                        data = handle.read(MAX_MEMBER_BYTES + 1)
                        if len(data) <= MAX_MEMBER_BYTES:
                            candidates.append(data.decode("utf-8", errors="ignore"))
    except tarfile.TarError:
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes)) as gz:
                data = gz.read(MAX_MEMBER_BYTES + 1)
                if len(data) <= MAX_MEMBER_BYTES:
                    candidates.append(data.decode("utf-8", errors="ignore"))
        except OSError:
            return None

    bodies: list[str] = []
    for tex in candidates:
        lines = [ln for ln in tex.splitlines() if not ln.lstrip().startswith("%")]
        body = "\n".join(lines)
        if m := re.search(r"\\begin\{document\}", body):
            body = body[m.end() :]
        if m := re.search(r"\\end\{document\}", body):
            body = body[: m.start()]
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
        if len(body) > 800:
            bodies.append(body)

    if not bodies:
        return None
    bodies.sort(key=len, reverse=True)
    return "\n\n".join(bodies[:2])


def fetch_arxiv(cutoff_date: str, target_bytes: int, max_chars: int = 35_000) -> list[dict]:
    """Fetch post-cutoff ArXiv papers across STEM categories."""
    categories = ["cs.LG", "math.CO", "physics.comp-ph", "stat.ML"]
    per_cat_target = max(target_bytes // len(categories), 50_000)
    cutoff_stamp = cutoff_date.replace("-", "") + "0000"

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    docs: list[dict] = []

    for cat in categories:
        collected = 0
        query = f"cat:{cat}+AND+submittedDate:[{cutoff_stamp}+TO+202712312359]"
        url = (
            f"https://export.arxiv.org/api/query?search_query={query}"
            f"&sortBy=submittedDate&sortOrder=descending&max_results=25"
        )
        try:
            xml_payload = _fetch_capped(session, url, max_bytes=5_000_000)
            if not xml_payload:
                continue
            root = _safe_parse_xml(xml_payload)
        except Exception as exc:
            console.print(f"[yellow]ArXiv warning ({cat}): {exc}[/yellow]")
            continue

        for entry in root.findall("atom:entry", ATOM_NS):
            if collected >= per_cat_target:
                break
            raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
            published = entry.findtext("atom:published", default="", namespaces=ATOM_NS)[:10]
            if not raw_id or published <= cutoff_date:
                continue

            arxiv_id = raw_id.rstrip("/").split("/")[-1]
            if not re.match(r"^[0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?$", arxiv_id):
                continue
            text = None
            try:
                ep_bytes = _fetch_capped(session, f"https://arxiv.org/e-print/{arxiv_id}")
                if ep_bytes:
                    text = _extract_latex_body(ep_bytes)
            except Exception:
                pass

            if not text:
                title = " ".join(entry.findtext("atom:title", default="", namespaces=ATOM_NS).split())
                summary = " ".join(entry.findtext("atom:summary", default="", namespaces=ATOM_NS).split())
                if len(summary) < 400:
                    continue
                text = f"# {title}\n\n{summary}"

            text = text[:max_chars].strip()
            n_bytes = len(text.encode("utf-8"))
            if n_bytes >= 1_000:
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
                collected += n_bytes
            time.sleep(1.0)

    return docs


def fetch_github(cutoff_date: str, target_bytes: int, max_chars: int = 30_000) -> list[dict]:
    """Fetch source files from MIT-licensed GitHub repositories created after cutoff_date."""
    languages = [
        ("Python", {".py"}),
        ("Rust", {".rs"}),
        ("TypeScript", {".ts", ".tsx"}),
        ("C++", {".cpp", ".cc", ".hpp", ".h"}),
    ]
    per_lang_target = max(target_bytes // len(languages), 50_000)
    skip_tokens = ("vendor/", "node_modules/", "generated", "min.", "pb.")

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    if token := os.environ.get("GITHUB_TOKEN"):
        session.headers["Authorization"] = f"Bearer {token}"

    docs: list[dict] = []
    for lang, exts in languages:
        collected = 0
        query = f"language:{lang} created:>{cutoff_date} license:mit stars:>=2 size:20..5000"
        try:
            resp = session.get(
                "https://api.github.com/search/repositories",
                params={"q": query, "sort": "stars", "order": "desc", "per_page": 12},
                timeout=25,
            )
            resp.raise_for_status()
            repos = resp.json().get("items", [])
        except Exception as exc:
            console.print(f"[yellow]GitHub warning ({lang}): {exc}[/yellow]")
            continue

        for repo in repos:
            if collected >= per_lang_target:
                break
            full_name = repo["full_name"]
            created_at = repo.get("created_at", "")[:10]
            branch = repo.get("default_branch", "main")
            if created_at <= cutoff_date:
                continue

            try:
                tree_resp = session.get(
                    f"https://api.github.com/repos/{full_name}/git/trees/{branch}",
                    params={"recursive": "1"},
                    timeout=20,
                )
                blobs = tree_resp.json().get("tree", []) if tree_resp.ok else []
            except Exception:
                continue

            files = [
                b["path"]
                for b in blobs
                if b.get("type") == "blob"
                and Path(b.get("path", "")).suffix in exts
                and 1_500 <= b.get("size", 0) <= 45_000
                and not any(s in b.get("path", "").lower() for s in skip_tokens)
            ]

            for rel_path in files[:3]:
                if collected >= per_lang_target:
                    break
                raw_url = f"https://raw.githubusercontent.com/{full_name}/{branch}/{rel_path}"
                try:
                    raw_bytes = _fetch_capped(session, raw_url, max_bytes=200_000, timeout=20)
                    if not raw_bytes:
                        continue
                    text = raw_bytes.decode("utf-8", errors="ignore")[:max_chars].strip()
                except Exception:
                    continue

                if _contains_secret(text):
                    continue

                n_bytes = len(text.encode("utf-8"))
                if n_bytes >= 1_200:
                    docs.append(
                        {
                            "id": f"github:{full_name}/{rel_path}",
                            "domain": "code",
                            "subdomain": lang,
                            "created_at": created_at,
                            "url": raw_url,
                            "utf8_bytes": n_bytes,
                            "text": text,
                        }
                    )
                    collected += n_bytes
            time.sleep(0.5)

    return docs


def fetch_wikipedia(
    cutoff_date: str,
    target_bytes: int,
    min_chars: int = 2_200,
    max_chars: int = 30_000,
) -> list[dict]:
    """Fetch newly created English Wikipedia articles."""
    api_url = "https://en.wikipedia.org/w/api.php"
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    docs: list[dict] = []
    seen_ids: set[int] = set()
    collected = 0
    rccontinue: str | None = None

    for _ in range(8):
        if collected >= target_bytes:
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
            data = session.get(api_url, params=params, timeout=25).json()
        except Exception as exc:
            console.print(f"[yellow]Wikipedia warning: {exc}[/yellow]")
            break

        created_map = {
            c["pageid"]: c.get("timestamp", "")[:10]
            for c in data.get("query", {}).get("recentchanges", [])
            if c.get("newlen", 0) >= min_chars
            and c.get("timestamp", "")[:10] > cutoff_date
            and c["pageid"] not in seen_ids
        }
        page_ids = list(created_map.keys())

        for i in range(0, len(page_ids), 20):
            if collected >= target_bytes:
                break
            batch = page_ids[i : i + 20]
            seen_ids.update(batch)
            time.sleep(0.6)

            try:
                resp = session.get(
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
                pages = resp.json().get("query", {}).get("pages", {})
            except Exception:
                continue

            for pid_str, page in pages.items():
                if collected >= target_bytes:
                    break
                extract = (page.get("extract") or "").strip()
                created_at = created_map.get(int(pid_str), "")
                if len(extract) < min_chars or created_at <= cutoff_date:
                    continue

                text = f"{page.get('title', '')}\n\n{extract}"[:max_chars].strip()
                n_bytes = len(text.encode("utf-8"))
                docs.append(
                    {
                        "id": f"wikipedia:{pid_str}",
                        "domain": "wikipedia",
                        "subdomain": "enwiki_new",
                        "created_at": created_at,
                        "url": page.get("fullurl", f"https://en.wikipedia.org/?curid={pid_str}"),
                        "utf8_bytes": n_bytes,
                        "text": text,
                    }
                )
                collected += n_bytes

        time.sleep(0.6)
        rccontinue = data.get("continue", {}).get("rccontinue")
        if not rccontinue:
            break

    return docs


def print_summary(docs: list[dict], out_path: Path) -> None:
    table = Table(title=f"Corpus Summary -> {out_path}")
    table.add_column("Domain", style="cyan")
    table.add_column("Documents", justify="right")
    table.add_column("UTF-8 KB", justify="right")
    table.add_column("Min Created Date", justify="center")

    by_domain: dict[str, list[dict]] = {}
    for doc in docs:
        by_domain.setdefault(doc["domain"], []).append(doc)

    total_bytes = 0
    for domain, items in sorted(by_domain.items()):
        n_bytes = sum(x["utf8_bytes"] for x in items)
        total_bytes += n_bytes
        table.add_row(
            domain,
            str(len(items)),
            f"{n_bytes / 1024:,.1f}",
            min(x["created_at"] for x in items),
        )

    table.add_section()
    table.add_row("TOTAL", str(len(docs)), f"{total_bytes / 1024:,.1f}", "-")
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff-date", default="2026-06-01")
    parser.add_argument("--target-mb", type=float, default=1.5)
    parser.add_argument("--output", type=Path, default=Path("data/corpus.jsonl"))
    args = parser.parse_args()

    total_bytes = int(args.target_mb * 1_000_000)
    console.print(f"[bold]Building post-{args.cutoff_date} corpus (~{args.target_mb:.1f} MB)...[/bold]")

    docs: list[dict] = []
    console.print("1/3 Fetching ArXiv STEM & math papers...")
    docs.extend(fetch_arxiv(args.cutoff_date, int(total_bytes * 0.35)))

    console.print("2/3 Fetching permissive post-cutoff GitHub code...")
    docs.extend(fetch_github(args.cutoff_date, int(total_bytes * 0.35)))

    console.print("3/3 Fetching newly created Wikipedia articles...")
    docs.extend(fetch_wikipedia(args.cutoff_date, int(total_bytes * 0.30)))

    if not docs:
        raise SystemExit("No documents collected. Check network connectivity.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print_summary(docs, args.output)


if __name__ == "__main__":
    main()

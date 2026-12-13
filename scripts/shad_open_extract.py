#!/usr/bin/env python3
"""
Deterministic parser & chunker for SHAD Open Materials Harvest ($0 LLM).

Subcommands:
  parse-repo       Extract & chunk clean text from a cloned repo (md/rst/tex/ipynb/pdf/pptx/html)
  fetch-handbooks  Politely fetch Yandex/SHAD Diplodoc Handbooks (with lossless LaTeX)
  fetch-syllabus   Parse https://shad.yandex.ru/courses into MD + JSON + chunks
"""

from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"

IGNORE_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env",
    ".ipynb_checkpoints", "build", "dist", ".mypy_cache", ".pytest_cache",
    ".cache", ".tox", ".eggs", "site-packages", "third_party", "vendor",
    ".github", ".gitlab", "images", "img", "pics", "figures", "fonts", "icons",
    ".next", ".nuxt", "target", "cmake-build-debug", "cmake-build-release",
}

ALLOWED_EXTS = {".md", ".markdown", ".rst", ".tex", ".ipynb", ".pdf", ".pptx", ".html", ".htm", ".txt"}

TXT_ALLOW_RE = re.compile(
    r"(readme|syllabus|notes|program|lecture|seminar|plan|outline|summary|overview|index|course|topics|schedule)",
    re.I,
)

IGNORE_FILE_RE = re.compile(
    r"^(license|copying|notice|authors|contributors|code_of_conduct|contributing|changelog|history|"
    r"package-lock\.json|yarn\.lock|pnpm-lock\.yaml|uv\.lock|poetry\.lock|cargo\.lock|"
    r"requirements.*\.txt|vocab.*|merges.*|stopwords.*|dict.*|words.*|\.ds_store)$",
    re.I,
)

BASE64_MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\(data:image/[^)]+\)", re.I)
BASE64_RAW_RE = re.compile(r"data:[a-z0-9.+-]+/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{80,}", re.I)
EXT_PRIORITY = {".md": 0, ".markdown": 0, ".ipynb": 1, ".pptx": 2, ".html": 3, ".htm": 3, ".tex": 4, ".rst": 4, ".txt": 5, ".pdf": 6}


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ").replace("\u200b", "")
    text = BASE64_MD_IMG_RE.sub(r"[\1 image omitted]", text)
    text = BASE64_RAW_RE.sub("[base64 data omitted]", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_readable_text(text: str, min_chars: int = 80) -> bool:
    if len(text) < min_chars:
        return False
    sample = text[:5000]
    good = sum(1 for ch in sample if ch.isalnum() or ch.isspace() or ch in ".,;:!?()[]{}<>-_=+/*\\'\"@#$%^&|~`№«»—–•")
    return (good / max(1, len(sample))) >= 0.65


class HTMLToMarkdown(HTMLParser):
    """Zero-dependency HTML -> Markdown converter preserving Diplodoc yfm-latex, KaTeX, code, tables, and reveal.js slides."""

    SKIP_TAGS = {"script", "style", "svg", "noscript", "iframe", "canvas", "nav", "footer", "button", "template"}

    def __init__(self, slide_mode: bool = False):
        super().__init__(convert_charrefs=True)
        self.slide_mode = slide_mode
        self.out: list[str] = []
        self.skip_depth = 0
        self.katex_html_depth = 0
        self.in_pre = False
        self.in_code = False
        self.in_annotation_tex = False
        self.tex_buf: list[str] = []
        self.tex_display = False
        self.katex_display_stack: list[bool] = []
        self.link_stack: list[tuple[str, int]] = []
        self.list_stack: list[tuple[str, int]] = []
        self.slide_idx = 0
        self.in_table_cell = False
        self.table_row: list[str] = []
        self.in_table = False

    def _emit(self, s: str) -> None:
        if self.in_annotation_tex:
            self.tex_buf.append(s)
        else:
            self.out.append(s)

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs = {k.lower(): (v or "") for k, v in attrs_list}
        cls = attrs.get("class", "")
        cls_tokens = set(cls.split())

        if self.skip_depth > 0:
            if tag in self.SKIP_TAGS:
                self.skip_depth += 1
            return

        if tag in self.SKIP_TAGS:
            self.skip_depth = 1
            return

        # Skip visual KaTeX HTML subtree when MathML annotation is present
        if "katex-html" in cls_tokens:
            self.katex_html_depth += 1
            return
        if self.katex_html_depth > 0:
            self.katex_html_depth += 1
            return

        if "katex-display" in cls_tokens:
            self.katex_display_stack.append(True)
        elif "katex" in cls_tokens:
            self.katex_display_stack.append(False)

        # Yandex Diplodoc LaTeX span: <span class="yfm-latex" data-content="..." data-options="...">
        if "yfm-latex" in cls_tokens and attrs.get("data-content"):
            raw_formula = urllib.parse.unquote(attrs["data-content"]).strip()
            display = False
            raw_opts = attrs.get("data-options", "")
            if raw_opts:
                try:
                    opts = json.loads(urllib.parse.unquote(raw_opts))
                    display = bool(opts.get("displayMode"))
                except Exception:
                    display = '"displayMode":true' in raw_opts
            if raw_formula:
                if display:
                    self._emit(f"\n\n$$\n{raw_formula}\n$$\n\n")
                else:
                    self._emit(f"${raw_formula}$")
            return

        # KaTeX / MathML <annotation encoding="application/x-tex">
        if tag == "annotation" and "tex" in attrs.get("encoding", "").lower():
            self.in_annotation_tex = True
            self.tex_buf = []
            self.tex_display = any(self.katex_display_stack)
            return

        if tag == "section" and self.slide_mode:
            self.slide_idx += 1
            self._emit(f"\n\n## Slide {self.slide_idx}\n\n")
            return

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(tag[1])
            self._emit(f"\n\n{'#' * level} ")
        elif tag == "p":
            self._emit("\n\n")
        elif tag == "br":
            self._emit("\n")
        elif tag == "hr":
            self._emit("\n\n---\n\n")
        elif tag == "blockquote":
            self._emit("\n\n> ")
        elif tag == "pre":
            self.in_pre = True
            lang = ""
            m = re.search(r"language-([a-zA-Z0-9_+-]+)", cls)
            if m:
                lang = m.group(1)
            self._emit(f"\n\n```{lang}\n")
        elif tag == "code":
            if not self.in_pre:
                self.in_code = True
                self._emit("`")
        elif tag == "ul":
            self.list_stack.append(("ul", 0))
            self._emit("\n")
        elif tag == "ol":
            self.list_stack.append(("ol", 0))
            self._emit("\n")
        elif tag == "li":
            indent = "  " * max(0, len(self.list_stack) - 1)
            if self.list_stack and self.list_stack[-1][0] == "ol":
                kind, n = self.list_stack[-1]
                n += 1
                self.list_stack[-1] = (kind, n)
                self._emit(f"\n{indent}{n}. ")
            else:
                self._emit(f"\n{indent}- ")
        elif tag in ("strong", "b"):
            self._emit("**")
        elif tag in ("em", "i") and not self.in_pre:
            self._emit("*")
        elif tag == "a":
            href = attrs.get("href", "").strip()
            if href and not href.startswith(("javascript:", "data:", "#")):
                self.link_stack.append((href, len(self.out)))
        elif tag == "table":
            self.in_table = True
            self._emit("\n\n")
        elif tag == "tr":
            self.table_row = []
        elif tag in ("td", "th"):
            self.in_table_cell = True
            self._emit(" | ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()

        if self.skip_depth > 0:
            if tag in self.SKIP_TAGS:
                self.skip_depth -= 1
            return

        if self.katex_html_depth > 0:
            self.katex_html_depth -= 1
            return

        if tag == "annotation" and self.in_annotation_tex:
            self.in_annotation_tex = False
            formula = "".join(self.tex_buf).strip()
            self.tex_buf = []
            if formula:
                if self.tex_display:
                    self._emit(f"\n\n$$\n{formula}\n$$\n\n")
                else:
                    self._emit(f"${formula}$")
            return

        if tag == "span" and self.katex_display_stack:
            # Conservative pop only on block boundaries handled below
            pass

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._emit("\n\n")
        elif tag == "p":
            self._emit("\n\n")
        elif tag == "pre":
            self.in_pre = False
            self._emit("\n```\n\n")
        elif tag == "code":
            if not self.in_pre and self.in_code:
                self.in_code = False
                self._emit("`")
        elif tag in ("ul", "ol"):
            if self.list_stack:
                self.list_stack.pop()
            self._emit("\n")
        elif tag in ("strong", "b"):
            self._emit("**")
        elif tag in ("em", "i") and not self.in_pre:
            self._emit("*")
        elif tag == "a" and self.link_stack:
            href, start_idx = self.link_stack.pop()
            label = "".join(self.out[start_idx:]).strip()
            if label and href and href != label and not label.startswith("["):
                self.out[start_idx:] = [f"[{label}]({href})"]
        elif tag == "tr":
            self._emit(" |\n")
        elif tag == "table":
            self.in_table = False
            self._emit("\n")
        elif tag == "div" and self.katex_display_stack:
            self.katex_display_stack.pop()

    def handle_data(self, data: str) -> None:
        if self.skip_depth > 0 or self.katex_html_depth > 0:
            return
        if self.in_annotation_tex:
            self.tex_buf.append(data)
            return
        if self.in_pre:
            self._emit(data)
        else:
            collapsed = re.sub(r"[ \t\r\n]+", " ", data)
            if collapsed:
                self._emit(collapsed)

    def get_markdown(self) -> str:
        raw = "".join(self.out)
        # Clean stray empty emphasis
        raw = re.sub(r"\*\*\s*\*\*", "", raw)
        return normalize_text(raw)


def html_to_markdown(raw_html: str, slide_mode: bool = False) -> str:
    if not slide_mode and ('class="slides"' in raw_html or "reveal.js" in raw_html.lower() or "marpit" in raw_html.lower()):
        slide_mode = True
    parser = HTMLToMarkdown(slide_mode=slide_mode)
    parser.feed(raw_html)
    parser.close()
    return parser.get_markdown()


def extract_ipynb(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    lang = (
        data.get("metadata", {}).get("kernelspec", {}).get("language")
        or data.get("metadata", {}).get("language_info", {}).get("name")
        or "python"
    )
    parts: list[str] = []
    for cell in data.get("cells", []):
        ctype = cell.get("cell_type")
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        src = normalize_text(str(src))
        if not src:
            continue
        if ctype == "markdown":
            parts.append(src)
        elif ctype == "code":
            # Strictly exclude outputs and base64 attachments; cap giant generated code blocks
            if len(src) > 6000:
                src = src[:6000] + "\n# [code cell truncated at 6000 chars]"
            parts.append(f"```{lang}\n{src}\n```")
    return normalize_text("\n\n".join(parts))


def extract_pptx(path: Path) -> str:
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    parts: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        slide_files = []
        for n in names:
            m = re.match(r"^ppt/slides/slide(\d+)\.xml$", n)
            if m:
                slide_files.append((int(m.group(1)), n))
        slide_files.sort(key=lambda x: x[0])

        def parse_xml_text(xml_bytes: bytes) -> str:
            root = ET.fromstring(xml_bytes)
            paras = []
            for p in root.findall(".//a:p", ns):
                runs = [t.text for t in p.findall(".//a:t", ns) if t.text]
                line = "".join(runs).strip()
                if line:
                    paras.append(line)
            return "\n".join(paras)

        for idx, sname in slide_files:
            slide_text = parse_xml_text(zf.read(sname))
            notes_text = ""
            # Check slide rels for exact notes target first
            rels_name = f"ppt/slides/_rels/slide{idx}.xml.rels"
            notes_target = None
            if rels_name in names:
                try:
                    rel_root = ET.fromstring(zf.read(rels_name))
                    for rel in rel_root:
                        rtype = rel.attrib.get("Type", "")
                        if "notesSlide" in rtype:
                            tgt = rel.attrib.get("Target", "")
                            if tgt:
                                resolved = os.path.normpath(os.path.join("ppt/slides", tgt)).replace("\\", "/")
                                if resolved in names:
                                    notes_target = resolved
                                    break
                except Exception:
                    pass
            if not notes_target:
                fallback = f"ppt/notesSlides/notesSlide{idx}.xml"
                if fallback in names:
                    notes_target = fallback
            if notes_target:
                try:
                    notes_text = parse_xml_text(zf.read(notes_target))
                except Exception:
                    notes_text = ""

            if slide_text or notes_text:
                block = f"## Slide {idx}\n{slide_text}"
                if notes_text:
                    block += f"\n\nNotes:\n{notes_text}"
                parts.append(block.strip())
    return normalize_text("\n\n".join(parts))


def extract_pdf(path: Path) -> str:
    text = ""
    try:
        proc = subprocess.run(
            ["/usr/bin/pdftotext", "-enc", "UTF-8", str(path), "-"],
            capture_output=True,
            timeout=45,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            text = proc.stdout.decode("utf-8", errors="replace")
    except Exception:
        text = ""

    if len(text.strip()) < 80:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = []
            for i, page in enumerate(reader.pages[:350], start=1):
                t = (page.extract_text() or "").strip()
                if t:
                    pages.append(f"## Page {i}\n{t}")
            text = "\n\n".join(pages)
        except Exception:
            pass
    else:
        # Convert form-feed page breaks into clean slide/page markers when deck has many pages
        raw_pages = [p.strip() for p in text.split("\f") if p.strip()]
        if len(raw_pages) > 1:
            text = "\n\n".join(f"## Page {i}\n{p}" for i, p in enumerate(raw_pages[:350], start=1))
        else:
            text = raw_pages[0] if raw_pages else ""

    text = re.sub(r"-\n([a-zа-яё])", r"\1", text)
    return normalize_text(text)


def extract_file(path: Path, max_chars: int = 350_000) -> str:
    ext = path.suffix.lower()
    if ext in (".md", ".markdown", ".rst", ".tex", ".txt"):
        txt = normalize_text(path.read_text(encoding="utf-8", errors="replace"))
    elif ext == ".ipynb":
        txt = extract_ipynb(path)
    elif ext == ".pptx":
        txt = extract_pptx(path)
    elif ext == ".pdf":
        txt = extract_pdf(path)
    elif ext in (".html", ".htm"):
        raw = path.read_text(encoding="utf-8", errors="replace")
        txt = html_to_markdown(raw)
    else:
        return ""
    if len(txt) > max_chars:
        txt = txt[:max_chars] + "\n\n[truncated at max file length]"
    return txt


HEADING_RE = re.compile(r"^(#{1,4}\s+.+|\\(?:sub)?section\*?\{[^}]+\})\s*$", re.M)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown/tex text by heading boundaries into (heading, body) pairs."""
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]
    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("", preamble))
    for i, m in enumerate(matches):
        heading = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body or heading:
            sections.append((heading, body))
    return sections


def split_large_block(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for para in paragraphs:
        if len(para) > max_chars:
            # Flush current first
            if cur:
                chunks.append(cur)
                cur = ""
            # Hard-split giant single paragraph on lines or words
            step = max(400, max_chars - overlap_chars)
            pos = 0
            while pos < len(para):
                piece = para[pos : pos + max_chars]
                if pos + max_chars < len(para):
                    cut = max(piece.rfind("\n"), piece.rfind(". "), piece.rfind(" "))
                    if cut > max_chars // 2:
                        piece = piece[:cut].strip()
                if piece:
                    chunks.append(piece)
                pos += max(200, len(piece) - overlap_chars)
            continue
        candidate = f"{cur}\n\n{para}" if cur else para
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                chunks.append(cur)
            tail = cur[-overlap_chars:].strip() if cur and overlap_chars > 0 else ""
            if tail:
                # Try starting overlap at word boundary
                sp = tail.find(" ")
                if 0 < sp < len(tail) // 2:
                    tail = tail[sp + 1 :]
                cur = f"{tail}\n\n{para}" if len(tail) + len(para) + 2 <= max_chars else para
            else:
                cur = para
    if cur:
        chunks.append(cur)
    return chunks


def chunk_markdown(
    text: str,
    doc_title: str,
    target_chars: int = 2000,
    max_chars: int = 2500,
    overlap_chars: int = 150,
    min_chars: int = 120,
) -> list[dict[str, str]]:
    """Semantic heading-aware chunking targeting ~1200-2500 chars with ~150 char overlap."""
    text = normalize_text(text)
    if len(text) < min_chars:
        return []

    sections = split_sections(text)
    raw_chunks: list[tuple[str, str]] = []
    buf_heading = ""
    buf_parts: list[str] = []
    buf_len = 0

    def flush_buf() -> None:
        nonlocal buf_heading, buf_parts, buf_len
        if buf_parts:
            joined = normalize_text("\n\n".join(buf_parts))
            if joined:
                raw_chunks.append((buf_heading, joined))
        buf_heading = ""
        buf_parts = []
        buf_len = 0

    for heading, body in sections:
        sec_text = f"{heading}\n\n{body}".strip() if heading and body else (heading or body)
        if not sec_text:
            continue

        if len(sec_text) > max_chars:
            flush_buf()
            prefix = f"{heading}\n\n" if heading else ""
            budget = max(800, max_chars - len(prefix))
            sub_parts = split_large_block(body or sec_text, budget, overlap_chars)
            for idx, sp in enumerate(sub_parts):
                full_sp = f"{prefix}{sp}".strip() if prefix and not sp.startswith(heading) else sp
                raw_chunks.append((heading or doc_title, full_sp))
            continue

        if buf_parts and (buf_len + len(sec_text) + 2 > target_chars):
            flush_buf()
        if not buf_heading and heading:
            buf_heading = heading
        buf_parts.append(sec_text)
        buf_len += len(sec_text) + 2

    flush_buf()

    # Merge trailing tiny chunk if possible
    if len(raw_chunks) >= 2 and len(raw_chunks[-1][1]) < 450 and len(raw_chunks[-2][1]) + len(raw_chunks[-1][1]) + 2 <= max_chars:
        prev_h, prev_t = raw_chunks[-2]
        _, last_t = raw_chunks.pop()
        raw_chunks[-1] = (prev_h, f"{prev_t}\n\n{last_t}")

    out: list[dict[str, str]] = []
    for i, (heading, body) in enumerate(raw_chunks):
        if len(body) < min_chars:
            continue
        clean_h = re.sub(r"^#{1,6}\s*", "", heading).strip()
        title = f"{doc_title} — {clean_h}" if clean_h and clean_h.lower() not in doc_title.lower() else doc_title
        out.append(
            {
                "chunk_idx": i,
                "section_title": title[:220],
                "body": body,
                "sha256": sha256_hex(re.sub(r"\s+", " ", body.lower()).strip()),
            }
        )
    return out


def should_parse_file(path: Path, rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts[:-1]:
        if part.lower() in IGNORE_DIRS or part.startswith("."):
            return False
    name = path.name
    if IGNORE_FILE_RE.match(name) or name.endswith((".min.html", ".min.js", ".min.css")):
        return False
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTS:
        return False
    try:
        sz = path.stat().st_size
    except OSError:
        return False
    if sz == 0 or sz > 60 * 1024 * 1024:
        return False
    if ext == ".txt":
        if sz > 200 * 1024 or not TXT_ALLOW_RE.search(name):
            return False
    return True


def cmd_parse_repo(args: argparse.Namespace) -> None:
    repo_dir = Path(args.repo_dir).resolve()
    files: list[tuple[int, str, Path]] = []
    for root, dirs, filenames in os.walk(repo_dir):
        dirs[:] = sorted(d for d in dirs if d.lower() not in IGNORE_DIRS and not d.startswith("."))
        for fn in sorted(filenames):
            p = Path(root) / fn
            rel = p.relative_to(repo_dir)
            if should_parse_file(p, rel.parts):
                files.append((EXT_PRIORITY.get(p.suffix.lower(), 9), rel.as_posix(), p))

    files.sort(key=lambda x: (x[0], x[1]))

    host = "gitlab" if "gitlab.com" in args.base_url else "github"
    blob_prefix = f"{args.base_url.rstrip('/')}/-/blob/{args.branch}" if host == "gitlab" else f"{args.base_url.rstrip('/')}/blob/{args.branch}"

    seen_hashes: set[str] = set()
    emitted = 0
    files_parsed = 0
    files_skipped = 0
    digest_manifest: list[tuple[str, str, int]] = []

    digest_dir = Path(args.export_digest_dir) if args.export_digest_dir else None
    if digest_dir:
        digest_dir.mkdir(parents=True, exist_ok=True)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fout:
        for _, rel_posix, fpath in files:
            if args.max_chunks > 0 and emitted >= args.max_chunks:
                files_skipped += 1
                continue
            try:
                text = extract_file(fpath)
            except Exception as e:
                print(f"[warn] parse failed {rel_posix}: {e}", file=sys.stderr)
                files_skipped += 1
                continue
            if not is_readable_text(text):
                files_skipped += 1
                continue

            files_parsed += 1
            encoded_rel = "/".join(urllib.parse.quote(seg) for seg in rel_posix.split("/"))
            permalink = f"{blob_prefix}/{encoded_rel}"
            gdrive_path = f"{args.gdrive_prefix.rstrip('/')}/{rel_posix}"
            doc_title = f"{args.org}/{args.repo}: {rel_posix}"

            if digest_dir:
                safe_out = re.sub(r"[^a-zA-Z0-9._-]+", "__", rel_posix).strip("_")
                if not safe_out.endswith(".md"):
                    safe_out += ".md"
                md_doc = (
                    f"---\n"
                    f"source: {args.org}/{args.repo}\n"
                    f"file: {rel_posix}\n"
                    f"url: {permalink}\n"
                    f"drive: {gdrive_path}\n"
                    f"---\n\n"
                    f"# {rel_posix}\n\n"
                    f"{text}\n"
                )
                (digest_dir / safe_out).write_text(md_doc, encoding="utf-8")
                digest_manifest.append((rel_posix, safe_out, len(text)))

            chunks = chunk_markdown(text, doc_title=doc_title)
            for ch in chunks:
                if args.max_chunks > 0 and emitted >= args.max_chunks:
                    break
                if ch["sha256"] in seen_hashes:
                    continue
                seen_hashes.add(ch["sha256"])
                rec = {
                    "doc_kind": "shad_open_repo",
                    "source_slug": args.source_slug,
                    "source_title": f"SHAD Open Repo: {args.org}/{args.repo}",
                    "folder_tag": "shad_open_repo",
                    "rel_path": rel_posix,
                    "chunk_idx": ch["chunk_idx"],
                    "title": ch["section_title"],
                    "permalink": permalink,
                    "gdrive_path": gdrive_path,
                    "body": ch["body"],
                    "content_sha256": ch["sha256"],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                emitted += 1

    if digest_dir and digest_manifest:
        idx_lines = [
            f"# {args.org}/{args.repo} — Compact Text Digest (Zero Binaries / Zero Base64)",
            "",
            f"- Repository: {args.base_url}",
            f"- Google Drive full copy: `{args.gdrive_prefix}`",
            f"- Parsed files: **{len(digest_manifest)}** | Indexed chunks: **{emitted}**",
            "",
            "## Files",
            "",
        ]
        for rel_posix, safe_out, chars in digest_manifest:
            idx_lines.append(f"- [{rel_posix}](./{safe_out}) ({chars:,} chars)")
        (digest_dir / "README.md").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "repo": f"{args.org}/{args.repo}",
                "files_found": len(files),
                "files_parsed": files_parsed,
                "files_skipped": files_skipped,
                "chunks_emitted": emitted,
            },
            ensure_ascii=False,
        )
    )


def http_get(url: str, retries: int = 4, base_delay: float = 1.0) -> str:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "ru,en;q=0.8"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(base_delay * (2 ** attempt))
                continue
            raise
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(base_delay * (2 ** attempt))
                continue
            raise
    raise last_err or RuntimeError(f"GET failed: {url}")


def walk_handbook_toc(items: list[dict[str, Any]], section_trail: list[str] | None = None) -> list[dict[str, str]]:
    trail = section_trail or []
    out: list[dict[str, str]] = []
    for it in items:
        name = normalize_text(str(it.get("name") or ""))
        href = str(it.get("href") or "").strip()
        if href and href != ".":
            out.append({"title": name or href, "href": href.lstrip("/"), "section": " > ".join(trail)})
        children = it.get("items") or []
        if children:
            next_trail = trail + ([name] if name else [])
            out.extend(walk_handbook_toc(children, next_trail))
    return out


def cmd_fetch_handbooks(args: argparse.Namespace) -> None:
    slugs = [s.strip() for s in args.slugs.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    min_interval = 1.0 / max(0.5, float(args.rate))
    last_req_ts = 0.0

    def polite_get(url: str) -> str:
        nonlocal last_req_ts
        wait = min_interval - (time.monotonic() - last_req_ts)
        if wait > 0:
            time.sleep(wait)
        last_req_ts = time.monotonic()
        return http_get(url)

    seen_hashes: set[str] = set()
    summary: dict[str, Any] = {}
    total_chunks = 0
    total_chapters = 0

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for slug in slugs:
            toc_url = f"https://contest.yandex.ru/tracks/{slug}/toc.js"
            toc_js = polite_get(toc_url)
            m = re.search(r"toc\s*=\s*(\{.*\})\s*;?\s*$", toc_js, re.S)
            if not m:
                raise RuntimeError(f"Unable to parse toc.js for handbook {slug}")
            toc = json.loads(m.group(1))
            entries = walk_handbook_toc(toc.get("items", []))
            # Deduplicate by href preserving order
            dedup_entries: list[dict[str, str]] = []
            seen_hrefs: set[str] = set()
            for e in entries:
                if e["href"] not in seen_hrefs:
                    seen_hrefs.add(e["href"])
                    dedup_entries.append(e)

            hb_dir = out_dir / slug
            raw_dir = hb_dir / "raw"
            md_dir = hb_dir / "md"
            raw_dir.mkdir(parents=True, exist_ok=True)
            md_dir.mkdir(parents=True, exist_ok=True)

            toc_lines = [f"# Yandex Handbook: `{slug}`", "", f"- Source: https://contest.yandex.ru/tracks/{slug}/", f"- Chapters: **{len(dedup_entries)}**", ""]
            hb_chunks = 0
            hb_ok = 0
            hb_errors: list[str] = []

            for idx, entry in enumerate(dedup_entries, start=1):
                href = entry["href"]
                title = entry["title"]
                section = entry["section"]
                url = f"https://contest.yandex.ru/tracks/{slug}/{href}"
                safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", href).strip("_")[:120]
                fname_base = f"{idx:03d}_{safe}"
                raw_file = raw_dir / f"{fname_base}.html"
                md_file = md_dir / f"{fname_base}.md"

                try:
                    if raw_file.exists() and raw_file.stat().st_size > 200:
                        page_html = raw_file.read_text(encoding="utf-8", errors="replace")
                    else:
                        page_html = polite_get(url)
                        raw_file.write_text(page_html, encoding="utf-8")

                    sm = re.search(r"<script[^>]+id=[\"']diplodoc-state[\"'][^>]*>(.*?)</script>", page_html, re.S)
                    if not sm:
                        hb_errors.append(f"{href}: missing diplodoc-state")
                        continue
                    state = json.loads(sm.group(1))
                    data = state.get("data") or {}
                    body_html = html_lib.unescape(str(data.get("html") or ""))
                    page_title = normalize_text(str(data.get("title") or title))
                    body_md = html_to_markdown(body_html, slide_mode=False)
                    if len(body_md) < 40:
                        hb_errors.append(f"{href}: empty markdown")
                        continue

                    full_md = (
                        f"---\n"
                        f"handbook: {slug}\n"
                        f"chapter_idx: {idx}\n"
                        f"section: {json.dumps(section, ensure_ascii=False)}\n"
                        f"title: {json.dumps(page_title, ensure_ascii=False)}\n"
                        f"url: {url}\n"
                        f"---\n\n"
                        f"# {page_title}\n\n"
                        f"{body_md}\n"
                    )
                    md_file.write_text(full_md, encoding="utf-8")
                    toc_lines.append(f"{idx}. [{page_title}](./md/{fname_base}.md) — {url}")
                    hb_ok += 1
                    total_chapters += 1

                    gdrive_path = f"{args.archive_root}/handbooks/{slug}/md/{fname_base}.md"
                    doc_title = f"Yandex Handbook [{slug}]: {section + ' > ' if section else ''}{page_title}"
                    chunks = chunk_markdown(body_md, doc_title=doc_title)
                    for ch in chunks:
                        if ch["sha256"] in seen_hashes:
                            continue
                        seen_hashes.add(ch["sha256"])
                        rec = {
                            "doc_kind": "yandex_handbook",
                            "source_slug": f"handbook/{slug}",
                            "source_title": f"Yandex Handbook ({slug})",
                            "folder_tag": "yandex_handbook",
                            "rel_path": f"{slug}/{href}",
                            "chunk_idx": ch["chunk_idx"],
                            "title": ch["section_title"],
                            "permalink": url,
                            "gdrive_path": gdrive_path,
                            "body": ch["body"],
                            "content_sha256": ch["sha256"],
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        hb_chunks += 1
                        total_chunks += 1
                except Exception as e:
                    hb_errors.append(f"{href}: {e}")
                    print(f"[warn] handbook {slug}/{href}: {e}", file=sys.stderr)

            (hb_dir / "TOC.md").write_text("\n".join(toc_lines) + "\n", encoding="utf-8")
            summary[slug] = {
                "toc_chapters": len(dedup_entries),
                "fetched_chapters": hb_ok,
                "chunks": hb_chunks,
                "errors": hb_errors[:10],
            }
            print(f"[handbook] {slug}: {hb_ok}/{len(dedup_entries)} chapters, {hb_chunks} chunks", file=sys.stderr)

    print(json.dumps({"ok": True, "total_chapters": total_chapters, "total_chunks": total_chunks, "by_handbook": summary}, ensure_ascii=False))


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9а-яА-ЯёЁ]+", "-", text.lower()).strip("-")
    return s[:80] or "course"


def extract_courses_from_global_state(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract all Fall + Spring courses cleanly from shad.yandex.ru/courses window.__GLOBAL_STATE__."""
    courses: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    def parse_spoiler_list(items: list[dict[str, Any]], semester_label: str) -> None:
        for it in items:
            if not isinstance(it, dict):
                continue
            title_obj = it.get("title")
            title_raw = title_obj.get("content", "") if isinstance(title_obj, dict) else str(title_obj or "")
            title = normalize_text(html_lib.unescape(re.sub(r"<[^>]+>", "", title_raw)))
            text_obj = it.get("text")
            html_body = text_obj.get("content", "") if isinstance(text_obj, dict) else str(text_obj or "")
            if not title or not html_body:
                continue
            key = (semester_label, title.lower())
            if key in seen_keys:
                continue
            seen_keys.add(key)

            # Separate left description and right syllabus (Программа:)
            left_m = re.search(r"spoiler-item-answer-call_left[^>]*>(.*?)</div>\s*<div class=\"spoiler-item-answer-call", html_body, re.S)
            right_m = re.search(r"spoiler-item-answer-call_right[^>]*>(.*?)</div>\s*</div>\s*$", html_body, re.S)
            if left_m and right_m:
                desc_md = html_to_markdown(left_m.group(1))
                prog_html = right_m.group(1)
                topics = [
                    normalize_text(html_to_markdown(li))
                    for li in re.findall(r"<li[^>]*>(.*?)</li>", prog_html, re.S | re.I)
                ]
                topics = [t for t in topics if t]
                prog_md = html_to_markdown(prog_html)
            else:
                desc_md = html_to_markdown(html_body)
                topics = [
                    normalize_text(html_to_markdown(li))
                    for li in re.findall(r"<li[^>]*>(.*?)</li>", html_body, re.S | re.I)
                ]
                topics = [t for t in topics if t]
                prog_md = ""

            courses.append(
                {
                    "semester": semester_label,
                    "title": title,
                    "slug": slugify(title),
                    "description": desc_md,
                    "topics": topics,
                    "program_md": prog_md,
                }
            )

    def walk(node: Any, semester_ctx: str = "Общие курсы") -> None:
        if isinstance(node, dict):
            ntype = node.get("type")
            props = node.get("props") or {}
            # Prefer children[] traversal for LcTabs so we assign exact tab semester labels
            if ntype == "LcTabs":
                children = node.get("children") or []
                tab_labels = ["Осенний семестр", "Весенний семестр"]
                # Try extracting tab titles from props if present
                tabs_prop = props.get("tabs") or []
                if isinstance(tabs_prop, list) and len(tabs_prop) == len(children):
                    extracted = []
                    for i, tp in enumerate(tabs_prop):
                        if isinstance(tp, dict):
                            lbl = tp.get("title") or tp.get("label") or tp.get("text")
                            if isinstance(lbl, dict):
                                lbl = lbl.get("content")
                            extracted.append(normalize_text(str(lbl or tab_labels[i] if i < len(tab_labels) else f"Семестр {i+1}")))
                        else:
                            extracted.append(tab_labels[i] if i < len(tab_labels) else f"Семестр {i+1}")
                    if any("семестр" in x.lower() for x in extracted):
                        tab_labels = extracted
                for i, child in enumerate(children):
                    lbl = tab_labels[i] if i < len(tab_labels) else f"Семестр {i+1}"
                    walk(child, lbl)
                return

            if ntype == "LcSpoiler":
                items = props.get("items") or []
                if isinstance(items, list) and items:
                    parse_spoiler_list(items, semester_ctx)
                return

            for child in (node.get("children") or []):
                walk(child, semester_ctx)
        elif isinstance(node, list):
            for el in node:
                walk(el, semester_ctx)

    walk(state.get("componentTree", {}))
    return courses


def cmd_fetch_syllabus(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    page_html = http_get("https://shad.yandex.ru/courses")
    state = None
    for sc in re.findall(r"<script[^>]*>(.*?)</script>", page_html, re.S):
        if "window.__GLOBAL_STATE__" in sc:
            state = json.loads(sc[sc.find("{") : sc.rfind("}") + 1])
            break
    if not state:
        raise RuntimeError("Could not locate window.__GLOBAL_STATE__ on shad.yandex.ru/courses")

    courses = extract_courses_from_global_state(state)
    (out_dir / "shad-courses-syllabus.json").write_text(
        json.dumps({"source": "https://shad.yandex.ru/courses", "count": len(courses), "courses": courses}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "# Программы курсов Школы анализа данных (ШАД Яндекса)",
        "",
        "- Источник: https://shad.yandex.ru/courses",
        f"- Всего курсов: **{len(courses)}**",
        "",
    ]
    by_sem: dict[str, list[dict[str, Any]]] = {}
    for c in courses:
        by_sem.setdefault(c["semester"], []).append(c)

    for sem, clist in by_sem.items():
        md_lines.append(f"## {sem} ({len(clist)} курсов)")
        md_lines.append("")
        for c in clist:
            md_lines.append(f"### {c['title']}")
            md_lines.append("")
            if c["description"]:
                md_lines.append(c["description"])
                md_lines.append("")
            if c["topics"]:
                md_lines.append("**Программа:**")
                for i, t in enumerate(c["topics"], start=1):
                    md_lines.append(f"{i}. {t}")
                md_lines.append("")
            elif c["program_md"]:
                md_lines.append(c["program_md"])
                md_lines.append("")

    (out_dir / "shad-courses-syllabus.md").write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    # Emit one (or chunked) record per course
    emitted = 0
    seen_hashes: set[str] = set()
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for c in courses:
            body_parts = [f"## {c['title']} ({c['semester']})"]
            if c["description"]:
                body_parts.append(c["description"])
            if c["topics"]:
                body_parts.append("**Программа курса:**\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(c["topics"], start=1)))
            elif c["program_md"]:
                body_parts.append(c["program_md"])
            full_text = normalize_text("\n\n".join(body_parts))
            url = f"https://shad.yandex.ru/courses#{urllib.parse.quote(c['slug'])}"
            gdrive_path = f"{args.archive_root}/syllabus/shad-courses-syllabus.md"
            chunks = chunk_markdown(full_text, doc_title=f"ШАД Программа курса: {c['title']} ({c['semester']})", min_chars=60)
            for ch in chunks:
                if ch["sha256"] in seen_hashes:
                    continue
                seen_hashes.add(ch["sha256"])
                rec = {
                    "doc_kind": "shad_syllabus",
                    "source_slug": "shad-syllabus",
                    "source_title": "SHAD Courses Syllabus (shad.yandex.ru/courses)",
                    "folder_tag": "shad_syllabus",
                    "rel_path": f"{c['semester']}/{c['title']}",
                    "chunk_idx": ch["chunk_idx"],
                    "title": ch["section_title"],
                    "permalink": url,
                    "gdrive_path": gdrive_path,
                    "body": ch["body"],
                    "content_sha256": ch["sha256"],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                emitted += 1

    print(
        json.dumps(
            {
                "ok": True,
                "courses": len(courses),
                "by_semester": {k: len(v) for k, v in by_sem.items()},
                "chunks_emitted": emitted,
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    p = argparse.ArgumentParser(description="SHAD Open Materials deterministic extractor")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_repo = sub.add_parser("parse-repo")
    p_repo.add_argument("--repo-dir", required=True)
    p_repo.add_argument("--org", required=True)
    p_repo.add_argument("--repo", required=True)
    p_repo.add_argument("--source-slug", required=True)
    p_repo.add_argument("--base-url", required=True)
    p_repo.add_argument("--branch", default="main")
    p_repo.add_argument("--gdrive-prefix", required=True)
    p_repo.add_argument("--out-jsonl", required=True)
    p_repo.add_argument("--export-digest-dir", default="")
    p_repo.add_argument("--max-chunks", type=int, default=1500)
    p_repo.set_defaults(func=cmd_parse_repo)

    p_hb = sub.add_parser("fetch-handbooks")
    p_hb.add_argument("--archive-root", default="archive:shad")
    p_hb.add_argument("--slugs", default="ml,math,cpp,algorithms,python,linux")
    p_hb.add_argument("--out-dir", required=True)
    p_hb.add_argument("--out-jsonl", required=True)
    p_hb.add_argument("--rate", type=float, default=2.5)
    p_hb.set_defaults(func=cmd_fetch_handbooks)

    p_syl = sub.add_parser("fetch-syllabus")
    p_syl.add_argument("--archive-root", default="archive:shad")
    p_syl.add_argument("--out-dir", required=True)
    p_syl.add_argument("--out-jsonl", required=True)
    p_syl.set_defaults(func=cmd_fetch_syllabus)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

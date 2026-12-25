from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class ParentChunk:
    parent_id: str
    doc_id: str
    section: str
    text: str
    has_table: bool = False


@dataclass
class ChildChunk:
    child_id: str
    parent_id: str
    doc_id: str
    section: str
    text: str
    is_table: bool = False

    @property
    def citation(self) -> str:
        return f"{self.doc_id}#{self.section}"


def _short_hash(content: str) -> str:
    return hashlib.sha1(content.encode("utf-8")).hexdigest()[:10]


def _is_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def split_markdown_blocks(section_text: str) -> list[tuple[str, bool]]:
    """Split section text into atomic blocks, keeping Markdown tables intact."""
    lines = section_text.splitlines()
    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_table = False

    def flush(is_tbl: bool) -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            blocks.append((joined, is_tbl))
        buf = []

    for line in lines:
        if _is_table_line(line):
            if not in_table:
                flush(False)
                in_table = True
            buf.append(line)
        else:
            if in_table:
                flush(True)
                in_table = False
            if not line.strip():
                flush(False)
            else:
                buf.append(line)

    flush(in_table)
    return blocks


def parse_markdown_sections(text: str, default_title: str) -> list[tuple[str, str]]:
    """Parse Markdown into (breadcrumb_section, body_text) pairs."""
    lines = text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    current_body: list[str] = []
    current_section = default_title

    def flush() -> None:
        nonlocal current_body
        body = "\n".join(current_body).strip()
        if body:
            sections.append((current_section, body))
        current_body = []

    for line in lines:
        m = HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_section = " > ".join(t for _, t in heading_stack)
        else:
            current_body.append(line)

    flush()
    return sections


def _split_long_paragraph(text: str, max_len: int, overlap: int) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    start = 0
    step = max(1, max_len - overlap)
    while start < len(text):
        end = min(len(text), start + max_len)
        # Try to break neatly on Chinese/English sentence punctuation
        if end < len(text):
            window = text[start:end]
            for sep in ("。", "；", "\n", "！", "？", ". "):
                idx = window.rfind(sep)
                if idx > max_len // 2:
                    end = start + idx + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + step, end - overlap)
    return chunks


def chunk_markdown_document(
    doc_id: str,
    markdown_text: str,
    parent_chunk_size: int = 1100,
    child_chunk_size: int = 320,
    child_overlap: int = 60,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Build Parent-Child chunks while preserving heading breadcrumbs and atomic tables."""
    sections = parse_markdown_sections(markdown_text, default_title=doc_id)
    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    for sec_idx, (section, body) in enumerate(sections):
        blocks = split_markdown_blocks(body)
        if not blocks:
            continue

        # 1) Group blocks into ParentChunks without splitting tables
        parent_groups: list[list[tuple[str, bool]]] = []
        cur_group: list[tuple[str, bool]] = []
        cur_len = 0

        for blk_text, is_tbl in blocks:
            blk_len = len(blk_text)
            if cur_group and cur_len + blk_len + 2 > parent_chunk_size:
                parent_groups.append(cur_group)
                cur_group = [(blk_text, is_tbl)]
                cur_len = blk_len
            else:
                cur_group.append((blk_text, is_tbl))
                cur_len += blk_len + 2
        if cur_group:
            parent_groups.append(cur_group)

        for p_idx, group in enumerate(parent_groups):
            parent_body = "\n\n".join(b[0] for b in group)
            parent_text = f"【{section}】\n{parent_body}"
            parent_id = f"{doc_id}:p{sec_idx}_{p_idx}_{_short_hash(parent_text)}"
            has_tbl = any(b[1] for b in group)
            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    doc_id=doc_id,
                    section=section,
                    text=parent_text,
                    has_table=has_tbl,
                )
            )

            # 2) Build ChildChunks under this parent (tables stay atomic)
            c_idx = 0
            text_buf: list[str] = []
            text_len = 0

            def flush_text_buf() -> None:
                nonlocal text_buf, text_len, c_idx
                if not text_buf:
                    return
                merged = "\n".join(text_buf).strip()
                for piece in _split_long_paragraph(merged, child_chunk_size, child_overlap):
                    child_text = f"【{section}】\n{piece}"
                    child_id = f"{parent_id}:c{c_idx}_{_short_hash(child_text)}"
                    children.append(
                        ChildChunk(
                            child_id=child_id,
                            parent_id=parent_id,
                            doc_id=doc_id,
                            section=section,
                            text=child_text,
                            is_table=False,
                        )
                    )
                    c_idx += 1
                text_buf = []
                text_len = 0

            for blk_text, is_tbl in group:
                if is_tbl:
                    flush_text_buf()
                    child_text = f"【{section}】\n{blk_text}"
                    child_id = f"{parent_id}:c{c_idx}_{_short_hash(child_text)}"
                    children.append(
                        ChildChunk(
                            child_id=child_id,
                            parent_id=parent_id,
                            doc_id=doc_id,
                            section=section,
                            text=child_text,
                            is_table=True,
                        )
                    )
                    c_idx += 1
                else:
                    if text_buf and text_len + len(blk_text) + 1 > child_chunk_size:
                        flush_text_buf()
                    text_buf.append(blk_text)
                    text_len += len(blk_text) + 1
            flush_text_buf()

    return parents, children


def load_directory(
    docs_dir: Path,
    parent_chunk_size: int = 1100,
    child_chunk_size: int = 320,
    child_overlap: int = 60,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Load all .md (and optional .pdf if pypdf installed) files from docs_dir."""
    all_parents: list[ParentChunk] = []
    all_children: list[ChildChunk] = []

    for path in sorted(docs_dir.iterdir()):
        if path.is_dir():
            continue
        suffix = path.suffix.lower()
        if suffix == ".md":
            text = path.read_text(encoding="utf-8")
            p, c = chunk_markdown_document(
                doc_id=path.name,
                markdown_text=text,
                parent_chunk_size=parent_chunk_size,
                child_chunk_size=child_chunk_size,
                child_overlap=child_overlap,
            )
            all_parents.extend(p)
            all_children.extend(c)
        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    f"检测到 PDF 文件 {path.name}，请先安装 pypdf（pip install pypdf）。"
                ) from exc
            reader = PdfReader(str(path))
            pages_md = []
            for idx, page in enumerate(reader.pages, start=1):
                extracted = (page.extract_text() or "").strip()
                if extracted:
                    pages_md.append(f"## 第 {idx} 页\n{extracted}")
            p, c = chunk_markdown_document(
                doc_id=path.name,
                markdown_text="\n\n".join(pages_md),
                parent_chunk_size=parent_chunk_size,
                child_chunk_size=child_chunk_size,
                child_overlap=child_overlap,
            )
            all_parents.extend(p)
            all_children.extend(c)

    return all_parents, all_children


class SQLiteKnowledgeStore:
    """Single-file SQLite store for Parent/Child chunks and dense embeddings."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS parents (
                parent_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                section TEXT NOT NULL,
                text TEXT NOT NULL,
                has_table INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS children (
                child_id TEXT PRIMARY KEY,
                parent_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                section TEXT NOT NULL,
                text TEXT NOT NULL,
                is_table INTEGER NOT NULL DEFAULT 0,
                embedding_json TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def clear(self) -> None:
        cur = self.conn.cursor()
        cur.execute("DELETE FROM children")
        cur.execute("DELETE FROM parents")
        self.conn.commit()

    def upsert_all(
        self,
        parents: Iterable[ParentChunk],
        children: Iterable[ChildChunk],
        embeddings: Iterable[list[float]],
    ) -> None:
        cur = self.conn.cursor()
        cur.executemany(
            "INSERT OR REPLACE INTO parents(parent_id, doc_id, section, text, has_table) VALUES (?, ?, ?, ?, ?)",
            [(p.parent_id, p.doc_id, p.section, p.text, int(p.has_table)) for p in parents],
        )
        cur.executemany(
            """
            INSERT OR REPLACE INTO children(child_id, parent_id, doc_id, section, text, is_table, embedding_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (c.child_id, c.parent_id, c.doc_id, c.section, c.text, int(c.is_table), json.dumps(vec))
                for c, vec in zip(children, embeddings)
            ],
        )
        self.conn.commit()

    def load_all(self) -> tuple[dict[str, ParentChunk], list[ChildChunk], list[list[float]]]:
        cur = self.conn.cursor()
        parents: dict[str, ParentChunk] = {}
        for row in cur.execute("SELECT parent_id, doc_id, section, text, has_table FROM parents"):
            parents[row[0]] = ParentChunk(
                parent_id=row[0],
                doc_id=row[1],
                section=row[2],
                text=row[3],
                has_table=bool(row[4]),
            )
        children: list[ChildChunk] = []
        vectors: list[list[float]] = []
        for row in cur.execute(
            "SELECT child_id, parent_id, doc_id, section, text, is_table, embedding_json FROM children"
        ):
            children.append(
                ChildChunk(
                    child_id=row[0],
                    parent_id=row[1],
                    doc_id=row[2],
                    section=row[3],
                    text=row[4],
                    is_table=bool(row[5]),
                )
            )
            vectors.append(json.loads(row[6]))
        return parents, children, vectors

    def stats(self) -> dict[str, int]:
        cur = self.conn.cursor()
        p_cnt = cur.execute("SELECT COUNT(*) FROM parents").fetchone()[0]
        c_cnt = cur.execute("SELECT COUNT(*) FROM children").fetchone()[0]
        t_cnt = cur.execute("SELECT COUNT(*) FROM children WHERE is_table = 1").fetchone()[0]
        return {"parents": p_cnt, "children": c_cnt, "table_children": t_cnt}

    def close(self) -> None:
        self.conn.close()

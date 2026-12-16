"""Convert a markdown file with headings, paragraphs, bullets, pipe tables and
fenced code blocks (rendered as preformatted monospace lines, for pseudocode)
into a .docx with real tables (python-docx). Usage: md_to_docx.py in.md out.docx"""

from __future__ import annotations

import re
import sys

import docx
from docx.shared import Pt

_TICK = re.compile(r"`([^`]*)`")


def _plain(text: str) -> str:
    """Inline code spans lose their backticks; Word has no inline code style worth the noise."""
    return _TICK.sub(r"\1", text)


def _add_code_block(d, code_lines: list[str]) -> None:
    for code in code_lines:
        p = d.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        run = p.add_run(code if code else " ")
        run.font.name = "Courier New"
        run.font.size = Pt(8)
    d.add_paragraph()


def main(src: str, dst: str) -> None:
    d = docx.Document()
    st = d.styles["Normal"]
    st.font.name = "Arial"
    st.font.size = Pt(9)
    lines = open(src, encoding="utf-8").read().split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        if m:
            d.add_heading(_plain(m.group(2).strip()), level=len(m.group(1)))
            i += 1
            continue
        if ln.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(lines[i].rstrip())
                i += 1
            i += 1  # closing fence
            _add_code_block(d, code_lines)
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            ncol = max(len(r) for r in rows)
            t = d.add_table(rows=len(rows), cols=ncol)
            t.style = "Table Grid"
            for r, cells in enumerate(rows):
                for c in range(ncol):
                    cell = t.cell(r, c)
                    cell.text = _plain(cells[c]) if c < len(cells) else ""
                    for p in cell.paragraphs:
                        for run in p.runs:
                            run.font.size = Pt(8)
                            if r == 0:
                                run.bold = True
            d.add_paragraph()
            continue
        if ln.lstrip().startswith(("- ", "* ")):
            d.add_paragraph(_plain(ln.lstrip()[2:].strip()), style="List Bullet")
            i += 1
            continue
        para = [ln.strip()]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("|", "#", "- ", "* ", "```")):
            para.append(lines[i].strip())
            i += 1
        d.add_paragraph(_plain(" ".join(para)))
    d.save(dst)
    print("wrote", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

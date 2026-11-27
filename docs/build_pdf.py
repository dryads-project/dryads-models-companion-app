"""Build the formal PDF from its Markdown source.

    python3 docs/build_pdf.py docs/dryads-models-documentation.md docs/dryads-models-documentation.pdf

Needs the Python packages `markdown` and `weasyprint` on the machine that runs
it (they are not part of the application). The source starts with a small
`key: value` header between `---` lines: title, subtitle, scope, organisation,
version, date. Images are referenced relative to the source file; a paragraph
ending in `{: .caption }` or `{: .note }` is styled as a caption or a note. Top-level (`#`) and second-level (`##`) headings form the table
of contents.
"""

import html
import re
import sys
from pathlib import Path

import markdown
from weasyprint import HTML

FENCE = "`" * 3


def split_front_matter(text: str) -> tuple[dict[str, str], str]:
    match = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not match:
        return {}, text
    meta = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, text[match.end():]


def indent_fences(md: str) -> str:
    """python-markdown ignores fenced code blocks nested in list items; turn
    those into indented code blocks, which it does nest correctly."""
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if indent == 0 or not stripped.startswith(FENCE):
            out.append(line)
            i += 1
            continue
        i += 1
        block = []
        while i < len(lines) and lines[i].strip() != FENCE:
            block.append(lines[i][indent:] if lines[i].strip() else "")
            i += 1
        i += 1
        out.append("")
        out.extend(("        " + row) if row else "" for row in block)
        out.append("")
    return "\n".join(out)


CSS = """
@page {
  size: A4;
  margin: 27mm 23mm 24mm 23mm;
  @top-left { content: "RUNNING_TITLE"; font: 8pt "Liberation Sans", Arial, sans-serif; color: #444;
              border-bottom: 0.5pt solid #1c3626; padding-bottom: 3pt; vertical-align: bottom; }
  @top-right { content: "Version VERSION"; font: 8pt "Liberation Sans", Arial, sans-serif; color: #444;
               border-bottom: 0.5pt solid #1c3626; padding-bottom: 3pt; vertical-align: bottom; }
  @bottom-left { content: "ORGANISATION"; font: 8pt "Liberation Sans", Arial, sans-serif; color: #444; }
  @bottom-right { content: "Page " counter(page) " of " counter(pages);
                  font: 8pt "Liberation Sans", Arial, sans-serif; color: #444; }
}
@page cover {
  margin: 0;
  @top-left { content: none; border: 0; } @top-right { content: none; border: 0; }
  @bottom-left { content: none; } @bottom-right { content: none; }
}

html { font: 10.5pt/1.45 "Liberation Serif", "DejaVu Serif", "Times New Roman", serif; color: #111; }
p { margin: 0 0 7pt; text-align: justify; hyphens: auto; orphans: 3; widows: 3; }
strong { font-weight: bold; }

.cover { page: cover; height: 297mm; box-sizing: border-box; padding: 52mm 28mm 30mm 28mm;
         border-left: 14mm solid #1c3626; position: relative; }
.cover .org { font: 11pt "Liberation Sans", Arial, sans-serif; letter-spacing: 0.22em; text-transform: uppercase;
              color: #1c3626; }
.cover .title { font: bold 34pt/1.15 "Liberation Sans", Arial, sans-serif; color: #111; margin-top: 34mm; }
.cover .subtitle { font: 16pt/1.3 "Liberation Sans", Arial, sans-serif; color: #1c3626; margin-top: 7mm; }
.cover .rule { width: 42mm; border-top: 2.5pt solid #1c3626; margin: 14mm 0 8mm; }
.cover .scope { font: 11.5pt/1.5 "Liberation Sans", Arial, sans-serif; color: #333; }
.cover .issue { position: absolute; left: 28mm; bottom: 30mm; font: 10.5pt/1.6 "Liberation Sans", Arial, sans-serif;
                color: #333; }
.cover .issue b { display: inline-block; width: 22mm; color: #111; }

h1, h2, h3 { font-family: "Liberation Sans", Arial, sans-serif; color: #1c3626; break-after: avoid; }
h1 { font-size: 16pt; margin: 22pt 0 9pt; padding-bottom: 4pt; border-bottom: 1pt solid #1c3626; }
h2 { font-size: 12pt; margin: 15pt 0 6pt; color: #111; }
h3 { font-size: 10.5pt; margin: 12pt 0 5pt; color: #111; }
h1.break { break-before: page; }
.toc-page { margin-top: 14pt; }
h1.first { margin-top: 0; }

.toc { list-style: none; padding: 0; margin: 0; font-family: "Liberation Sans", Arial, sans-serif; }
.toc li { margin: 0; }
.toc a { color: #111; text-decoration: none; display: block; }
.toc a::after { content: leader(".") target-counter(attr(href), page); }
.toc .l1 { font-weight: bold; font-size: 10.5pt; margin-top: 5pt; line-height: 1.35; }
.toc .l2 { font-size: 9.5pt; padding-left: 7mm; line-height: 1.36; }

a { color: #1c3626; text-decoration: none; }
code { font: 8.6pt "DejaVu Sans Mono", "Liberation Mono", monospace; }
pre { background: #f4f6f2; border: 0.5pt solid #b9c4b4; padding: 7pt 9pt; margin: 6pt 0 10pt;
      white-space: pre-wrap; overflow-wrap: anywhere; break-inside: avoid; }
pre code { font-size: 8.2pt; line-height: 1.38; }

table { border-collapse: collapse; width: 100%; margin: 6pt 0 12pt; font-size: 9.5pt; line-height: 1.35;
        border-top: 1pt solid #1c3626; border-bottom: 1pt solid #1c3626; }
th { font-family: "Liberation Sans", Arial, sans-serif; font-size: 8.8pt; text-align: left; padding: 4.5pt 6pt;
     background: #e9eee6; border-bottom: 0.6pt solid #1c3626; }
td { padding: 4.5pt 6pt; vertical-align: top; border-bottom: 0.4pt solid #c5cdc1; overflow-wrap: break-word; }
tr:last-child td { border-bottom: 0; }
tr { break-inside: avoid; }
table.kv thead { display: none; }
table.kv td:first-child { font-family: "Liberation Sans", Arial, sans-serif; font-size: 8.8pt; font-weight: bold;
                          width: 30%; background: #e9eee6; }

img { display: block; max-width: 100%; margin: 9pt auto 4pt; border: 0.6pt solid #9aa896;
      break-after: avoid; }
p.caption { font: italic 8.8pt "Liberation Sans", Arial, sans-serif; color: #444; text-align: center;
            margin: 0 0 12pt; break-before: avoid; }
p.note { border-left: 2.5pt solid #1c3626; background: #f4f6f2; padding: 6pt 9pt; text-align: left; }
ul, ol { margin: 0 0 7pt; padding-left: 16pt; }
li { margin: 2pt 0; text-align: justify; }
"""


def build(src: Path, dst: Path) -> None:
    meta, text = split_front_matter(src.read_text())
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists", "attr_list"])
    body = md.convert(indent_fences(text))

    # Key/value tables (empty header row) get their own style.
    body = re.sub(
        r"<table>(\s*<thead>\s*<tr>\s*(?:<th></th>\s*)+</tr>\s*</thead>)", r'<table class="kv">\1', body
    )

    # Front section (everything before the first numbered heading), then the
    # contents page, then the body; annexes start on a new page.
    tokens = md.toc_tokens
    first_numbered = next(t for t in tokens if re.match(r"\d", t["name"]))
    marker = f'<h1 id="{first_numbered["id"]}">'
    front, rest = body.split(marker, 1)
    front = front.replace("<h1 ", '<h1 class="first" ', 1)
    rest = f'<h1 class="break" id="{first_numbered["id"]}">' + rest
    first_annex = next((t for t in tokens if t["name"].startswith("Annex")), None)
    if first_annex:
        rest = rest.replace(f'<h1 id="{first_annex["id"]}">', f'<h1 class="break" id="{first_annex["id"]}">')

    entries = []
    for top in tokens:
        if top is not first_numbered and tokens.index(top) < tokens.index(first_numbered):
            continue
        entries.append(f'<li class="l1"><a href="#{top["id"]}">{html.escape(top["name"])}</a></li>')
        for sub in top["children"]:
            entries.append(f'<li class="l2"><a href="#{sub["id"]}">{html.escape(sub["name"])}</a></li>')
    toc = '<div class="toc-page"><h1>Contents</h1><ul class="toc">' + "".join(entries) + "</ul></div>"

    esc = {k: html.escape(v) for k, v in meta.items()}
    cover = (
        '<div class="cover">'
        f'<div class="org">{esc.get("organisation", "")}</div>'
        f'<div class="title">{esc.get("title", "")}</div>'
        f'<div class="subtitle">{esc.get("subtitle", "")}</div>'
        '<div class="rule"></div>'
        f'<div class="scope">{esc.get("scope", "")}</div>'
        f'<div class="issue"><b>Version</b>{esc.get("version", "")}<br><b>Date</b>{esc.get("date", "")}</div>'
        "</div>"
    )
    running = f'{meta.get("title", "")} — {meta.get("subtitle", "")}'.replace('"', "'")
    css = (
        CSS.replace("RUNNING_TITLE", running)
        .replace("VERSION", meta.get("version", ""))
        .replace("ORGANISATION", meta.get("organisation", "").replace('"', "'"))
    )
    document = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{html.escape(running)}</title><style>{css}</style></head>"
        f"<body>{cover}{front}{toc}{rest}</body></html>"
    )
    HTML(string=document, base_url=str(src.parent)).write_pdf(str(dst))
    print("wrote", dst, dst.stat().st_size, "bytes")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))

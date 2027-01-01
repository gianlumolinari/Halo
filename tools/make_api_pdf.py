"""The guide to the library, docs/api, as one PDF.

    python tools/make_api_pdf.py [out.pdf]

Needs xelatex and Pygments. The chapters are written for GitHub; this script turns the part of Markdown they use into
LaTeX: headings, paragraphs, lists, tables, code, formulas and links."""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pygments import highlight
from pygments.formatters import LatexFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "docs" / "api"
REPO = "https://github.com/gianlumolinari/Halo/blob/main/"
FORMAT = LatexFormatter(style="friendly", verboptions=r"breaklines,breakanywhere,fontsize=\footnotesize,xleftmargin=3mm")
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "∎": r"\hfill$\mdlgwhtsquare$"}

HEAD = r"""\documentclass[10pt,a4paper,oneside]{book}
\usepackage{amsmath}
\usepackage{fontspec}
\usepackage{unicode-math}
\setmainfont{STIXTwoText}[Extension=.otf, UprightFont=*-Regular, BoldFont=*-Bold, ItalicFont=*-Italic, BoldItalicFont=*-BoldItalic]
\setmathfont{STIXTwoMath-Regular.otf}
\setmonofont{DejaVuSansMono}[Extension=.ttf, UprightFont=*, BoldFont=*-Bold, ItalicFont=*-Oblique, BoldItalicFont=*-BoldOblique, Scale=0.82]
\usepackage[margin=24mm,headheight=14pt]{geometry}
\usepackage[export]{adjustbox}
\usepackage{microtype,xcolor,longtable,booktabs,array,fancyvrb,fvextra,titlesec,fancyhdr,enumitem,xurl}
\definecolor{navy}{HTML}{12356B}
\usepackage[colorlinks,allcolors=navy,bookmarksnumbered]{hyperref}
\hypersetup{pdftitle={Halo: guide to the library}, pdfauthor={Gianluca Molinari}}
\setcounter{secnumdepth}{-1}
\setcounter{tocdepth}{1}
\titleformat{\chapter}{\huge\bfseries\color{navy}}{}{0pt}{}
\titleformat{\section}{\Large\bfseries\color{navy}}{}{0pt}{}
\titlespacing*{\chapter}{0pt}{0pt}{18pt}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small\nouppercase{\leftmark}}\fancyhead[R]{\small\thepage}
\renewcommand{\chaptermark}[1]{\markboth{#1}{}}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\small\thepage}\renewcommand{\headrulewidth}{0pt}}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt plus 2pt}
\setlist{nosep,leftmargin=6mm}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.15}
\allowdisplaybreaks
"""


def anchor(title: str) -> str:
    """The name GitHub gives to a heading."""
    t = re.sub(r"[`*]", "", title).strip().lower()
    return re.sub(r"[^\w\- ]", "", t).replace(" ", "-")


def escape(text: str) -> str:
    return "".join(SPECIAL.get(c, c) for c in text)


def code(text: str) -> str:
    return r"\texttt{" + re.sub(r"(\\_|[.,(/=:])", r"\1\\allowbreak{}", escape(text)) + "}"


def target(link: str, page: str) -> tuple[str, str]:
    """(\"in\", label) for a place in the guide, (\"out\", address) for everything else."""
    if link.startswith("http"):
        return "out", link
    name, _, part = link.partition("#")
    name = name or page
    if (API / name).exists() and name != "reference.md" and "/" not in name:
        return "in", f"{name}#{part}" if part else name
    path = (API / name).resolve().relative_to(ROOT)
    return "out", REPO + str(path) + (f"#{part}" if part else "")


def inline(text: str, page: str) -> str:
    """Links, code, formulas, bold and italic text of one paragraph."""
    keep = []

    def hold(s):
        keep.append(s)
        return f"\x00{len(keep) - 1}\x01"

    text = re.sub(r"\$`([^`]+)`\$", r"$\1$", text)          # the form that GitHub needs inside italic text
    text = re.sub(r"(?<!`)`([^`]+)`(?!`)", lambda m: hold(code(m[1])), text)
    text = re.sub(r"(?<!\\)\$([^$]+)\$", lambda m: hold(f"${m[1]}$"), text)
    text = re.sub(r"<(https?://[^>]+)>", lambda m: hold(rf"\url{{{m[1]}}}"), text)

    def link(m):
        kind, to = target(m[2], page)
        to = to.replace("%", r"\%").replace("#", r"\#")
        words = marks(m[1])
        return hold(rf"\hyperlink{{{to}}}{{{words}}}" if kind == "in" else rf"\href{{{to}}}{{{words}}}")

    def marks(s):
        s = "".join(SPECIAL.get(c, c) if c not in "*\\" else c for c in s)
        s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
        s = re.sub(r"\*(.+?)\*", r"\\emph{\1}", s)
        return re.sub(r"(?<![\w.])\((\d+\.\d+)\)", r"(\\hyperlink{eq\1}{\1})", s)

    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, text)
    text = marks(text)
    while "\x00" in text:
        text = re.sub("\x00(\\d+)\x01", lambda m: keep[int(m[1])], text)
    return text


def table(rows: list[str], page: str) -> str:
    split = [[c.strip().replace("\x02", r"\|") for c in r.strip().strip("|").replace(r"\|", "\x02").split("|")] for r in rows]
    head, body = split[0], split[2:]
    size = [max(len(re.sub(r"\]\([^)]*\)", "", r[k])) for r in split if k < len(r)) for k in range(len(head))]
    size = [max(8.0, min(s, 90)) ** 0.75 for s in size]
    width = [s / sum(size) for s in size]
    spec = "".join(rf"@{{}}>{{\raggedright\arraybackslash}}p{{\dimexpr {w:.3f}\linewidth-3mm\relax}}@{{\hspace{{3mm}}}}" for w in width)
    line = lambda r: " & ".join(inline(c, page) for c in r) + r" \\"
    out = [r"{\small\begin{longtable}{" + spec + "}", r"\toprule", " & ".join(r"\textbf{" + inline(c, page) + "}" for c in head) + r" \\",
           r"\midrule\endhead", r"\bottomrule\endfoot"]
    return "\n".join(out + [line(r) for r in body] + [r"\end{longtable}}"])


def formula(lines: list[str]) -> str:
    body = "\n".join(lines).strip()
    body = re.sub(r"\\qquad\\text\{\(([\d.]+)\)\}$", r"\\tag{\1}", body)        # the chapters do without \tag, which GitHub shows wrongly in Chrome
    tag = re.search(r"\\tag\{([\d.]+)\}", body)
    mark = rf"\raisebox{{12pt}}[0pt][0pt]{{\hypertarget{{eq{tag[1]}}}{{}}}}" if tag else ""
    return mark + "\\begin{equation*}\n" + body + "\n\\end{equation*}"


def convert(path: Path) -> str:
    page, out = path.name, []
    text = path.read_text(encoding="utf-8")
    text = text.replace(" All chapters are also available as [one PDF](halo-library-guide.pdf).", "")
    text = re.sub(r"\*\*Contents\*\*\n\n(- .*\n)+", "", text)            # the PDF has one table of contents for all chapters
    lines = text.split("\n")
    k = 0
    while k < len(lines):
        s = lines[k]
        if s.startswith("```"):
            j = next(i for i in range(k + 1, len(lines)) if lines[i].startswith("```"))
            block = lines[k + 1:j]
            if s == "```math":
                while out and out[-1] == "":
                    out.pop()
                out.append(formula(block))
            else:
                out.append(highlight("\n".join(block), PythonLexer(), FORMAT))
            k = j + 1
            continue
        if m := re.match(r"(#+) (.*)", s):
            kind = {1: "chapter", 2: "section"}.get(len(m[1]), "subsection")
            place = page if kind == "chapter" else f"{page}#{anchor(m[2])}"
            place = place.replace("#", r"\#")
            out.append(rf"\{kind}{{\texorpdfstring{{{inline(m[2], page)}}}{{{escape(re.sub(r'[`*$]', '', m[2]))}}}}}\hypertarget{{{place}}}{{}}")
            k += 1
        elif s.startswith("|"):
            j = k
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            out.append(table(lines[k:j], page))
            k = j
        elif m := re.match(r"!\[[^\]]*\]\(([^)]+)\.svg\)$", s):               # a figure; the next paragraph is its caption
            caption = inline(lines[k + 2], page)
            out.append(rf"\begin{{figure}}[htbp]\centering\includegraphics[max width=\linewidth]{{{API / m[1]}.pdf}}\par\vspace{{1mm}}"
                       rf"\parbox{{0.94\linewidth}}{{\small {caption}}}\end{{figure}}")
            k += 3
        elif m := re.match(r"(- |\d+\. )", s):
            kind = "itemize" if m[1] == "- " else "enumerate"
            pattern, items = (r"- (.*)" if kind == "itemize" else r"\d+\. (.*)"), []
            while k < len(lines) and (n := re.match(pattern, lines[k])):
                items.append(r"\item " + inline(n[1], page))
                k += 1
            out.append("\n".join([rf"\begin{{{kind}}}", *items, rf"\end{{{kind}}}"]))
        else:
            out.append(inline(s, page))
            k += 1
    return "\n".join(out)


def version() -> str:
    return re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]


def main(out: Path) -> int:
    pages = [API / "README.md", *sorted(API.glob("[01]*.md"))]
    title = (r"\begin{document}\frontmatter\begin{titlepage}\vspace*{55mm}{\Huge\bfseries\color{navy}Halo\par}\vspace{4mm}"
             r"{\LARGE Guide to the library\par}\vspace{4mm}{\large Equations of motion, theorems, derivations and examples\par}"
             rf"\vfill{{\large Version {version()}\par}}\vspace{{2mm}}\url{{https://github.com/gianlumolinari/Halo}}\end{{titlepage}}"
             r"\tableofcontents\mainmatter")
    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / "guide.tex"
        tex.write_text("\n".join([HEAD, FORMAT.get_style_defs(), title, *[convert(p) for p in pages], r"\end{document}"]), encoding="utf-8")
        for _ in range(3):
            r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=tmp, capture_output=True, text=True, errors="replace")
            if r.returncode:
                shutil.copy(tex, out.with_suffix(".tex"))
                print(r.stdout[-3000:])
                return 1
        log = (Path(tmp) / "guide.log").read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"(Overfull \\hbox \(([\d.]+)pt too wide\).*|Missing character.*|.*name\{[^}]*\} has been referenced but does not exist.*)", log):
            if not m[2] or float(m[2]) > 4:
                print(m[1])
        shutil.copy(Path(tmp) / "guide.pdf", out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else API / "halo-library-guide.pdf"))

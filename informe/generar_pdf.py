"""
Generador editorial del Informe Técnico — Diabetes Prediction Challenge.

Lee `informe/informe_tecnico.md` y genera **`informe/informe_tecnico.pdf`**
con diseño institucional de la Universidad Europea (logo oficial, portada con
cabecera en azul marino y rojo corporativo, tarjetas estadísticas KPI, recuadros
redondeados, tablas estilizadas, figuras enmarcadas y numeración de páginas).

Si `pdflatex` no está disponible en el equipo (o si se pasa `--html`), genera
`informe/informe_tecnico.html` con la misma identidad visual listo para exportar
a PDF desde el navegador (`Ctrl+P -> Guardar como PDF`).

Uso desde la raíz del proyecto:
    python informe/generar_pdf.py
    python informe/generar_pdf.py --html
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

INFORME_DIR = Path(__file__).resolve().parent
REPO_DIR = INFORME_DIR.parent
MD_PATH = INFORME_DIR / "informe_tecnico.md"
PDF_PATH = INFORME_DIR / "informe_tecnico.pdf"
HTML_PATH = INFORME_DIR / "informe_tecnico.html"
LOGO_PATH = INFORME_DIR / "assets" / "logo_ue.png"

# ---------------------------------------------------------------------------
# Utilidades de escape y formato inline para LaTeX
# ---------------------------------------------------------------------------

LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

UNICODE_TO_LATEX = {
    "×": r"$\times$",
    "≤": r"$\le$",
    "≥": r"$\ge$",
    "≈": r"$\approx$",
    "±": r"$\pm$",
    "σ": r"$\sigma$",
    "β": r"$\beta$",
    "λ": r"$\lambda$",
    "→": r"$\rightarrow$",
    "–": "--",
    "—": "---",
    "−": r"$-$",
    "“": "``",
    "”": "''",
    "‘": "`",
    "’": "'",
}


def escape_latex_plain(text: str) -> str:
    """Escapa texto plano para LaTeX preservando acentos UTF-8 y símbolos."""
    out: list[str] = []
    for ch in text:
        if ch in UNICODE_TO_LATEX:
            out.append(UNICODE_TO_LATEX[ch])
        elif ch in LATEX_SPECIALS:
            out.append(LATEX_SPECIALS[ch])
        else:
            out.append(ch)
    return "".join(out)


def escape_code_latex(code: str) -> str:
    """Escapa texto dentro de \\texttt{...} permitiendo saltos de línea limpios."""
    parts = []
    for ch in code:
        if ch == "_":
            parts.append(r"\_\allowbreak{}")
        elif ch == "/":
            parts.append(r"/\allowbreak{}")
        elif ch in UNICODE_TO_LATEX:
            parts.append(UNICODE_TO_LATEX[ch])
        elif ch in LATEX_SPECIALS:
            parts.append(LATEX_SPECIALS[ch])
        else:
            parts.append(ch)
    return "".join(parts)


INLINE_TOKEN_RE = re.compile(
    r"(\$\$.+?\$\$|\$[^$\n]+?\$|`[^`\n]+?`|\*\*\*[^*\n]+?\*\*\*|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*|\[[^\]\n]+\]\(https?://[^\s)]+\)|https?://[^\s)\]>]+)"
)


def inline_md_to_latex(text: str) -> str:
    """Convierte formato inline Markdown (negrita, cursiva, código, math, URL)."""
    result: list[str] = []
    pos = 0
    for match in INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            result.append(escape_latex_plain(text[pos:match.start()]))
        tok = match.group(0)
        if tok.startswith("$$") and tok.endswith("$$"):
            result.append(tok)
        elif tok.startswith("$") and tok.endswith("$"):
            result.append(tok)
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            result.append(r"{\small\texttt{" + escape_code_latex(inner) + "}}")
        elif tok.startswith("***") and tok.endswith("***"):
            result.append(r"\textbf{\textit{" + inline_md_to_latex(tok[3:-3]) + "}}")
        elif tok.startswith("**") and tok.endswith("**"):
            result.append(r"\textbf{" + inline_md_to_latex(tok[2:-2]) + "}")
        elif tok.startswith("*") and tok.endswith("*"):
            result.append(r"\textit{" + inline_md_to_latex(tok[1:-1]) + "}")
        elif tok.startswith("[") and "](" in tok and tok.endswith(")"):
            m_link = re.match(r"^\[([^\]]+)\]\((https?://[^\s)]+)\)$", tok)
            if m_link:
                label, url = m_link.group(1), m_link.group(2)
                result.append(r"\href{" + url + "}{" + escape_latex_plain(label) + "}")
            else:
                result.append(escape_latex_plain(tok))
        elif tok.startswith("http://") or tok.startswith("https://"):
            result.append(r"\url{" + tok + "}")
        pos = match.end()
    if pos < len(text):
        result.append(escape_latex_plain(text[pos:]))
    return "".join(result)


def resolve_image_path(raw_path: str) -> Path:
    """Resuelve una ruta de imagen relativa a `informe/`."""
    candidate = (INFORME_DIR / raw_path).resolve()
    if candidate.exists():
        return candidate
    return (REPO_DIR / raw_path).resolve()


def latex_path(path: Path) -> str:
    """Devuelve la ruta POSIX para \\includegraphics."""
    return str(path).replace("\\", "/")


# ---------------------------------------------------------------------------
# Parser de portada y cuerpo Markdown -> LaTeX
# ---------------------------------------------------------------------------

def parse_cover_and_body(md_text: str) -> tuple[dict, str]:
    """Separa los metadatos de la portada (antes de '## 1.') del cuerpo."""
    match = re.search(r"(?m)^##\s+1\.", md_text)
    if match:
        cover_md = md_text[:match.start()]
        body_md = md_text[match.start():]
    else:
        cover_md = ""
        body_md = md_text

    meta: dict = {
        "title": "Informe Técnico",
        "subtitle": "",
        "institution": "Universidad Europea",
        "program": "Máster Universitario en Inteligencia Artificial",
        "fields": [],
        "members": [],
    }

    in_members = False
    for raw_line in cover_md.splitlines():
        line = raw_line.strip()
        if not line or line == "---":
            continue
        if line.startswith("# "):
            meta["title"] = line[2:].strip()
        elif line.startswith("### "):
            meta["subtitle"] = line[4:].strip()
        elif line.lower().startswith("**integrantes"):
            in_members = True
        elif in_members and line.startswith("- "):
            meta["members"].append(line[2:].strip())
        elif line.startswith("- **") and ":**" in line:
            in_members = False
            m = re.match(r"-\s*\*\*(.+?):\*\*\s*(.+)", line)
            if m:
                meta["fields"].append((m.group(1).strip(), m.group(2).strip()))
        elif line.startswith("**") and line.endswith("**"):
            clean = line[2:-2].strip()
            if "universidad" in clean.lower():
                meta["institution"] = clean
            elif "máster" in clean.lower() or "master" in clean.lower():
                meta["program"] = clean

    # Extraer roles desde la sección "## 7. Reparto de tareas" si existe
    roles_map: dict[str, str] = {}
    sec7 = re.search(r"(?ms)^##\s+7\.\s+Reparto.*?$(.+)", body_md)
    if sec7:
        for row in sec7.group(1).splitlines():
            row = row.strip()
            if not row.startswith("|") or "---" in row:
                continue
            cols = [c.strip() for c in row.strip("|").split("|")]
            if len(cols) >= 2:
                name_clean = re.sub(r"\*", "", cols[0]).strip()
                role_clean = re.sub(r"\*", "", cols[1]).strip()
                if name_clean.lower() not in ("integrante", "miembro"):
                    roles_map[name_clean] = role_clean
    meta["roles_map"] = roles_map
    return meta, body_md


def build_kpi_strip_latex(items: list[tuple[str, str, str]], palette: list[str] | None = None) -> str:
    """Genera una fila moderna de tarjetas KPI estadísticas redondeadas."""
    if not items:
        return ""
    colors = palette or ["uered", "uenavy", "ueteal", "ueslate"]
    n = len(items)
    gap_cm = 0.25
    total_gap = gap_cm * (n - 1)
    width_expr = f"\\dimexpr(\\textwidth-{total_gap:.2f}cm)/{n}\\relax"

    cards = []
    for idx, (val, label, note) in enumerate(items):
        accent = colors[idx % len(colors)]
        note_line = (
            f"\\\\[1.5pt]{{\\fontsize{{6.8}}{{8}}\\selectfont\\textcolor{{uemuted}}{{{inline_md_to_latex(note)}}}}}"
            if note
            else ""
        )
        cards.append(
            f"\\begin{{tcolorbox}}[enhanced,width={width_expr},nobeforeafter,"
            f"equal height group=kpig{abs(hash(items[0][0])) % 9999},"
            f"colback=uecard,colframe=ueborder,boxrule=0.5pt,arc=4pt,"
            f"borderline north={{2.6pt}}{{0pt}}{{{accent}}},"
            f"left=4pt,right=4pt,top=6pt,bottom=6pt,valign=center,halign=center]\n"
            f"{{\\fontsize{{13.5}}{{15}}\\selectfont\\bfseries\\textcolor{{{accent}}}{{{inline_md_to_latex(val)}}}}}\\\\[2pt]\n"
            f"{{\\fontsize{{7.4}}{{9}}\\selectfont\\bfseries\\textcolor{{uenavy}}{{{inline_md_to_latex(label)}}}}}"
            f"{note_line}\n"
            f"\\end{{tcolorbox}}"
        )
    return (
        "\n\\vspace{0.35em}\n"
        "\\noindent" + f"\\hspace{{{gap_cm:.2f}cm}}\n".join(cards) + "\n"
        "\\vspace{0.45em}\n"
    )


def build_cover_latex(meta: dict) -> str:
    title = inline_md_to_latex(meta["title"])
    subtitle = inline_md_to_latex(meta["subtitle"])
    institution = escape_latex_plain(meta["institution"].upper())
    program = escape_latex_plain(meta["program"])

    if LOGO_PATH.exists():
        logo_node = (
            f"\\includegraphics[height=1.65cm]{{{latex_path(LOGO_PATH)}}}"
        )
        logo_header_tex = (
            "\\begin{tikzpicture}[remember picture,overlay]\n"
            "  \\fill[uenavy] (current page.north west) rectangle ([yshift=-3.6cm]current page.north east);\n"
            "  \\fill[uered] ([yshift=-3.6cm]current page.north west) rectangle ([yshift=-3.82cm]current page.north east);\n"
            "  \\node[anchor=west,text=white] at ([xshift=1.9cm,yshift=-1.65cm]current page.north west) {%\n"
            "    \\begin{minipage}{11.5cm}\n"
            f"      {{\\fontsize{{19}}{{22}}\\selectfont\\bfseries {institution}}}\\\\[4pt]\n"
            f"      {{\\normalsize\\textcolor{{uebannertext}}{{{program}}}}}\n"
            "    \\end{minipage}%\n"
            "  };\n"
            "  \\node[anchor=east] at ([xshift=-1.9cm,yshift=-1.8cm]current page.north east) {%\n"
            f"    {logo_node}%\n"
            "  };\n"
            "  % Franja inferior decorativa\n"
            "  \\fill[uered] (current page.south west) rectangle ([yshift=0.35cm]current page.south east);\n"
            "  \\fill[uenavy] ([yshift=0.35cm]current page.south west) rectangle ([yshift=0.52cm]current page.south east);\n"
            "\\end{tikzpicture}\n"
        )
    else:
        logo_header_tex = (
            "\\begin{tikzpicture}[remember picture,overlay]\n"
            "  \\fill[uenavy] (current page.north west) rectangle ([yshift=-3.6cm]current page.north east);\n"
            "  \\fill[uered] ([yshift=-3.6cm]current page.north west) rectangle ([yshift=-3.82cm]current page.north east);\n"
            "  \\node[anchor=west,text=white] at ([xshift=1.9cm,yshift=-1.65cm]current page.north west) {%\n"
            "    \\begin{minipage}{14cm}\n"
            f"      {{\\fontsize{{19}}{{22}}\\selectfont\\bfseries {institution}}}\\\\[4pt]\n"
            f"      {{\\normalsize\\textcolor{{uebannertext}}{{{program}}}}}\n"
            "    \\end{minipage}%\n"
            "  };\n"
            "  \\fill[uered] (current page.south west) rectangle ([yshift=0.35cm]current page.south east);\n"
            "  \\fill[uenavy] ([yshift=0.35cm]current page.south west) rectangle ([yshift=0.52cm]current page.south east);\n"
            "\\end{tikzpicture}\n"
        )

    fields_rows = []
    for k, v in meta["fields"]:
        fields_rows.append(
            f"    \\textbf{{\\textcolor{{uenavy}}{{{escape_latex_plain(k)}}}}} & "
            f"{inline_md_to_latex(v)} \\\\[0.08cm]"
        )
    fields_block = "\n".join(fields_rows)

    roles_map = meta.get("roles_map", {})
    member_rows = []
    for idx, member in enumerate(meta["members"]):
        m_clean = re.sub(r"\*", "", member).strip()
        role = roles_map.get(m_clean, "")
        bg = r"\rowcolor{uebg} " if idx % 2 == 1 else ""
        if role:
            member_rows.append(
                f"        {bg}\\textbf{{\\textcolor{{uenavy}}{{{escape_latex_plain(m_clean)}}}}} & "
                f"{escape_latex_plain(role)} \\\\"
            )
        else:
            member_rows.append(
                f"        {bg}\\multicolumn{{2}}{{l}}{{{escape_latex_plain(m_clean)}}} \\\\"
            )
    members_block = "\n".join(member_rows)

    cover_kpis = build_kpi_strip_latex([
        ("700.000", "Registros Train", "300.000 en test"),
        ("24", "Variables", "15 num. / 9 cat."),
        ("3", "Modelos ML", "Lineal + Árboles"),
        ("ROC-AUC", "Métrica Principal", "Validación 3-fold"),
    ], palette=["uenavy", "ueslate", "ueteal", "uered"])

    return rf"""
\begin{{titlepage}}
    \thispagestyle{{empty}}
    {logo_header_tex}

    \vspace*{{2.8cm}}

    % Etiqueta superior de tipo de documento
    \noindent\colorbox{{ueredsoft}}{{\parbox{{8.0cm}}{{\centering\vspace{{3pt}}\footnotesize\bfseries\textcolor{{uered}}{{INFORME TÉCNICO DE PROYECTO GRUPAL}}\vspace{{3pt}}}}}}

    \vspace{{0.35cm}}

    % Título con barra lateral roja (sin guiones forzados)
    \begin{{tcolorbox}}[enhanced,colback=white,colframe=white,boxrule=0pt,
        borderline west={{4.2pt}}{{0pt}}{{uered}},left=14pt,right=4pt,top=4pt,bottom=4pt]
        \raggedright
        {{\fontsize{{24}}{{30}}\selectfont\bfseries\textcolor{{uenavy}}{{{title}}}}}\\[0.30cm]
        {{\large\textit{{\textcolor{{uemuted}}{{{subtitle}}}}}}}
    \end{{tcolorbox}}

    \vspace{{0.35cm}}

    % Resumen visual del proyecto (mini-cuadros estadísticos)
    {cover_kpis}

    \vspace{{0.35cm}}

    % Tarjeta redondeada de datos académicos
    \begin{{tcolorbox}}[enhanced,colback=uebg,colframe=ueborder,boxrule=0.7pt,arc=6pt,
        borderline west={{3.2pt}}{{0pt}}{{uenavy}},left=12pt,right=12pt,top=8pt,bottom=6pt,
        title={{\small\bfseries\textcolor{{uenavy}}{{DATOS DE LA ENTREGA}}}},
        colbacktitle=uebg,coltitle=uenavy,boxed title style={{boxrule=0pt,colframe=uebg}},
        attach boxed title to top left={{yshift=-2mm,xshift=4mm}}]
        \renewcommand{{\arraystretch}}{{1.14}}
        \begin{{tabular}}{{@{{}}p{{0.31\linewidth}}p{{0.66\linewidth}}@{{}}}}
{fields_block}
        \end{{tabular}}
    \end{{tcolorbox}}

    \vfill

    % Tarjeta de integrantes del equipo
    \begin{{tcolorbox}}[enhanced,colback=white,colframe=ueborder,boxrule=0.7pt,arc=6pt,
        left=0pt,right=0pt,top=0pt,bottom=0pt,clip upper,
        title={{\small\bfseries\textcolor{{white}}{{INTEGRANTES DEL EQUIPO}}}},
        colbacktitle=uenavy,coltitle=white,halign title=center,
        toptitle=5pt,bottomtitle=5pt]
        \renewcommand{{\arraystretch}}{{1.32}}
        \setlength{{\tabcolsep}}{{10pt}}
        \begin{{tabular}}{{p{{0.46\linewidth}}p{{0.45\linewidth}}}}
{members_block}
        \end{{tabular}}
    \end{{tcolorbox}}

    \vspace{{0.35cm}}
    \begin{{center}}
        {{\footnotesize\textcolor{{uemuted}}{{Universidad Europea — Máster Universitario en Inteligencia Artificial}}}}
    \end{{center}}
\end{{titlepage}}
\setcounter{{page}}{{1}}
"""


def parse_table_alignment(sep_line: str, n_cols: int) -> list[str]:
    parts = [p.strip() for p in sep_line.strip().strip("|").split("|")]
    aligns: list[str] = []
    for i in range(n_cols):
        p = parts[i] if i < len(parts) else ""
        if p.startswith(":") and p.endswith(":"):
            aligns.append("c")
        elif p.endswith(":"):
            aligns.append("r")
        else:
            aligns.append("l")
    return aligns


IMG_ONLY_RE = re.compile(r"^!\[(.*?)\]\((.+?)\)$")


def is_side_by_side_image_table(rows: list[list[str]]) -> bool:
    """Detecta tablas Markdown usadas para poner 2 imágenes lado a lado."""
    if len(rows) == 2 and all(IMG_ONLY_RE.match(c.strip()) for c in rows[1] if c.strip()):
        return True
    return False


def render_table_latex(header: list[str], align_line: str, body_rows: list[list[str]]) -> str:
    if is_side_by_side_image_table([header] + body_rows):
        imgs = []
        for cell in body_rows[0]:
            m = IMG_ONLY_RE.match(cell.strip())
            if m:
                imgs.append(resolve_image_path(m.group(2).strip()))
        if len(imgs) == 2:
            return (
                "\\begin{figure}[H]\n"
                "  \\centering\n"
                "  \\begin{tcolorbox}[enhanced,width=0.49\\textwidth,nobeforeafter,"
                "colback=white,colframe=ueborder,boxrule=0.5pt,arc=4pt,left=3pt,right=3pt,top=3pt,bottom=3pt]\n"
                f"    \\includegraphics[width=\\linewidth]{{{latex_path(imgs[0])}}}\n"
                "  \\end{tcolorbox}\\hfill\n"
                "  \\begin{tcolorbox}[enhanced,width=0.48\\textwidth,nobeforeafter,"
                "colback=white,colframe=ueborder,boxrule=0.5pt,arc=4pt,left=3pt,right=3pt,top=3pt,bottom=3pt]\n"
                f"    \\includegraphics[width=\\linewidth]{{{latex_path(imgs[1])}}}\n"
                "  \\end{tcolorbox}\n"
                "\\end{figure}\n"
            )

    n_cols = len(header)
    aligns = parse_table_alignment(align_line, n_cols)
    col_spec = "".join(aligns)
    lens = [
        max([len(re.sub(r"[`*$]", "", r[i])) for r in [header] + body_rows if i < len(r)] + [1])
        for i in range(n_cols)
    ]
    wrap_mode = sum(min(x, 45) for x in lens) > 85
    if wrap_mode:
        w = [min(max(x, 9), 45) ** 0.85 for x in lens]
        col_spec = "".join(f"p{{{(0.97 - n_cols * 0.026) * x / sum(w):.3f}\\linewidth}}" for x in w)

    header_tex = " & ".join(
        r"\textcolor{white}{\textbf{" + inline_md_to_latex(c) + "}}" for c in header
    ) + r" \\"

    rows_tex = []
    for idx, row in enumerate(body_rows):
        padded = row + [""] * max(0, n_cols - len(row))
        bg = r"\rowcolor{uebg} " if idx % 2 == 1 else ""
        rows_tex.append(
            bg + " & ".join(inline_md_to_latex(c) for c in padded[:n_cols]) + r" \\"
        )

    return (
        "\\begin{center}\n"
        "\\vspace{-0.25em}\n"
        "\\begin{tcolorbox}[enhanced,colback=white,colframe=ueborder,boxrule=0.6pt,arc=5pt,"
        "left=0pt,right=0pt,top=0pt,bottom=0pt,clip upper]\n"
        "\\renewcommand{\\arraystretch}{1.16}\n"
        "\\setlength{\\tabcolsep}{6pt}\n"
        + ("\\small\n" if wrap_mode else "\\resizebox{\\linewidth}{!}{%\n")
        + f"\\begin{{tabular}}{{{col_spec}}}\n"
        "\\rowcolor{uenavy}\n"
        f"{header_tex}\n"
        + "\n".join(rows_tex) + "\n"
        "\\end{tabular}%\n"
        + ("" if wrap_mode else "}\n")
        + 
        "\\end{tcolorbox}\n"
        "\\end{center}\n"
        "\\vspace{-0.45em}\n"
    )


def format_section_heading_latex(text: str) -> str:
    """Renderiza '## N. Título' con una pastilla roja numerada muy llamativa."""
    m = re.match(r"^(\d+\.)\s*(.+)$", text)
    if m:
        num, title = m.group(1).rstrip("."), m.group(2).strip()
        badge = (
            f"\\tcbox[enhanced,on line,colback=uered,colframe=uered,arc=3pt,"
            f"boxrule=0pt,left=5pt,right=5pt,top=2pt,bottom=2pt]"
            f"{{\\color{{white}}\\bfseries\\normalsize {num}}}"
        )
        return r"\section*{" + badge + r"\hspace{6pt}" + inline_md_to_latex(title) + "}"
    return r"\section*{" + inline_md_to_latex(text) + "}"


def convert_body_md_to_latex(body_md: str) -> str:
    lines = body_md.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        raw = lines[i]
        stripped = raw.strip()

        if not stripped:
            i += 1
            continue

        # Bloque especial :::kpi ... :::
        if stripped == ":::kpi":
            i += 1
            kpi_items: list[tuple[str, str, str]] = []
            while i < n and lines[i].strip() != ":::":
                kline = lines[i].strip()
                if kline:
                    parts = [p.strip() for p in kline.split("|")]
                    val = parts[0] if len(parts) > 0 else ""
                    lbl = parts[1] if len(parts) > 1 else ""
                    note = parts[2] if len(parts) > 2 else ""
                    kpi_items.append((val, lbl, note))
                i += 1
            if i < n and lines[i].strip() == ":::":
                i += 1
            out.append(build_kpi_strip_latex(kpi_items))
            continue

        # Regla horizontal sutil
        if stripped == "---":
            out.append(r"\vspace{0.18em}{\color{ueborder}\hrule height 0.45pt}\vspace{0.28em}")
            i += 1
            continue

        # Encabezados
        if stripped.startswith("## "):
            out.append(format_section_heading_latex(stripped[3:].strip()))
            i += 1
            continue
        if stripped.startswith("### "):
            bar = r"\textcolor{uered}{\rule[-1.5pt]{3pt}{11pt}}\hspace{5pt}"
            out.append(r"\subsection*{" + bar + inline_md_to_latex(stripped[4:].strip()) + "}")
            i += 1
            continue
        if stripped.startswith("#### "):
            out.append(r"\subsubsection*{" + inline_md_to_latex(stripped[5:].strip()) + "}")
            i += 1
            continue

        # Bloque de cita / nota de guía (tarjeta moderna redondeada)
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip()[1:].strip())
                i += 1
            q_tex = " \\\\ ".join(inline_md_to_latex(ql) for ql in q_lines if ql)
            out.append(
                "\\begin{tcolorbox}[enhanced,colback=uecallout,colframe=ueredsoft,"
                "boxrule=0.5pt,arc=4pt,borderline west={3.2pt}{0pt}{uered},"
                "left=9pt,right=9pt,top=6pt,bottom=6pt]\n"
                "{\\small\\textcolor{uemuted}{" + q_tex + "}}\n"
                "\\end{tcolorbox}\n"
            )
            continue

        # Tabla Markdown
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1]):
            header = [c.strip() for c in stripped.strip("|").split("|")]
            align_line = lines[i + 1]
            i += 2
            body_rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                body_rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append(render_table_latex(header, align_line, body_rows))
            continue

        # Imagen individual enmarcada
        img_m = IMG_ONLY_RE.match(stripped)
        if img_m:
            img_path = resolve_image_path(img_m.group(2).strip())
            out.append(
                "\\begin{figure}[H]\n"
                "  \\centering\n"
                "  \\begin{tcolorbox}[enhanced,width=0.82\\textwidth,colback=white,"
                "colframe=ueborder,boxrule=0.5pt,arc=5pt,left=5pt,right=5pt,top=5pt,bottom=5pt]\n"
                f"    \\includegraphics[width=\\linewidth]{{{latex_path(img_path)}}}\n"
                "  \\end{tcolorbox}\n"
                "\\end{figure}\n"
            )
            i += 1
            continue

        # Lista con viñetas (viñetas en rojo UE)
        if stripped.startswith("- ") or stripped.startswith("* "):
            items: list[str] = []
            while i < n and (lines[i].strip().startswith("- ") or lines[i].strip().startswith("* ")):
                items.append(lines[i].strip()[2:].strip())
                i += 1
            out.append(
                "\\begin{itemize}[leftmargin=1.4em,itemsep=1.5pt,topsep=2pt,parsep=0pt,"
                "label={\\textcolor{uered}{\\small\\textbullet}}]\n"
                + "\n".join(r"  \item " + inline_md_to_latex(it) for it in items)
                + "\n\\end{itemize}\n"
            )
            continue

        # Lista numerada
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                items.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                i += 1
            out.append(
                "\\begin{enumerate}[leftmargin=1.6em,itemsep=1.5pt,topsep=2pt,parsep=0pt,"
                "label={\\textbf{\\textcolor{uered}{\\arabic*.}}}]\n"
                + "\n".join(r"  \item " + inline_md_to_latex(it) for it in items)
                + "\n\\end{enumerate}\n"
            )
            continue

        # Leyenda de tabla o figura
        if stripped.startswith("*") and stripped.endswith("*") and not stripped.startswith("**"):
            inner = stripped[1:-1].strip()
            if inner.startswith(("Tabla ", "Figura ")):
                out.append(
                    "\\begin{center}\n"
                    "{\\footnotesize\\textcolor{uemuted}{"
                    + inline_md_to_latex(inner)
                    + "}}\n"
                    "\\end{center}\n"
                    "\\vspace{0.25em}\n"
                )
                i += 1
                continue

        # Párrafo normal
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt == ":::kpi"
                or nxt.startswith(("#", ">", "|", "- ", "* ", "!["))
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        para_text = " ".join(para_lines)
        out.append(inline_md_to_latex(para_text) + "\n")

    return "\n".join(out)


def build_full_latex(md_text: str) -> str:
    meta, body_md = parse_cover_and_body(md_text)
    cover_tex = build_cover_latex(meta)
    body_tex = convert_body_md_to_latex(body_md)

    if LOGO_PATH.exists():
        header_logo = (
            f"\\raisebox{{-0.14cm}}{{\\includegraphics[height=0.46cm]{{{latex_path(LOGO_PATH)}}}}}"
            "\\hspace{6pt}"
        )
    else:
        header_logo = ""

    return rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage[top=1.75cm,bottom=1.65cm,left=1.80cm,right=1.80cm,headheight=18pt]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{colortbl}}
\usepackage{{xcolor}}
\usepackage{{enumitem}}
\usepackage{{float}}
\usepackage{{fancyhdr}}
\usepackage{{titlesec}}
\usepackage{{lastpage}}
\usepackage{{tikz}}
\usepackage[most]{{tcolorbox}}
\usepackage{{hyperref}}

% Paleta institucional basada en el logo oficial de la Universidad Europea
\definecolor{{uered}}{{HTML}}{{E52421}}
\definecolor{{ueredsoft}}{{HTML}}{{FCE8E7}}
\definecolor{{uenavy}}{{HTML}}{{142D4C}}
\definecolor{{ueslate}}{{HTML}}{{264B77}}
\definecolor{{ueteal}}{{HTML}}{{0F766E}}
\definecolor{{uebg}}{{HTML}}{{F3F6FB}}
\definecolor{{uecard}}{{HTML}}{{FAFBFD}}
\definecolor{{uecallout}}{{HTML}}{{FFF6F5}}
\definecolor{{ueborder}}{{HTML}}{{CBD5E1}}
\definecolor{{uemuted}}{{HTML}}{{475569}}
\definecolor{{uebannertext}}{{HTML}}{{DCE6F2}}

\hypersetup{{
    colorlinks=true,
    linkcolor=uenavy,
    urlcolor=uered,
    pdftitle={{Informe Técnico — Diabetes Prediction Challenge (S5E12)}},
    pdfauthor={{Equipo Máster en Inteligencia Artificial — Universidad Europea}}
}}

% Estilo editorial de títulos
\titleformat{{\section}}
    {{\large\bfseries\color{{uenavy}}}}
    {{}}{{0em}}{{}}[{{\vspace{{3pt}}\color{{uered}}\titlerule[1.3pt]}}]
\titlespacing*{{\section}}{{0pt}}{{8pt}}{{4pt}}

\titleformat{{\subsection}}
    {{\normalsize\bfseries\color{{ueslate}}}}
    {{}}{{0em}}{{}}
\titlespacing*{{\subsection}}{{0pt}}{{10pt}}{{4pt}}

\titleformat{{\subsubsection}}
    {{\small\bfseries\color{{uenavy}}}}
    {{}}{{0em}}{{}}
\titlespacing*{{\subsubsection}}{{0pt}}{{7pt}}{{3pt}}

% Encabezado y pie de página modernos
\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[L]{{{header_logo}\footnotesize\textcolor{{uenavy}}{{\textbf{{Universidad Europea}} — Máster en IA}}}}
\fancyhead[R]{{\footnotesize\textcolor{{uemuted}}{{ML Challenge: Diabetes Prediction (S5E12)}}}}
\fancyfoot[L]{{\footnotesize\textcolor{{uemuted}}{{Informe Técnico — Grupo Máster en Inteligencia Artificial}}}}
\fancyfoot[R]{{\colorbox{{uenavy}}{{\makebox[2.35cm][c]{{\strut\scriptsize\bfseries\textcolor{{white}}{{Página \thepage\ de \pageref*{{LastPage}}}}}}}}}}
\renewcommand{{\headrulewidth}}{{0.6pt}}
\renewcommand{{\footrulewidth}}{{0.4pt}}
\renewcommand{{\headrule}}{{\hbox to\headwidth{{\color{{uered}}\leaders\hrule height \headrulewidth\hfill}}}}
\renewcommand{{\footrule}}{{\hbox to\headwidth{{\color{{ueborder}}\leaders\hrule height \footrulewidth\hfill}}}}

\setlength{{\parskip}}{{0.26em}}
\setlength{{\parindent}}{{0pt}}
\emergencystretch=1.6em

\begin{{document}}
{cover_tex}
{body_tex}
\end{{document}}
"""


def compile_pdf(md_text: str) -> bool:
    """Compila `informe_tecnico.pdf` con pdflatex si está disponible."""
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        return False

    tex_source = build_full_latex(md_text)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tex_file = tmp / "informe_tecnico.tex"
        tex_file.write_text(tex_source, encoding="utf-8")

        # Dos pasadas para resolver correctamente tikz remember picture y LastPage
        for pass_num in (1, 2):
            proc = subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "-output-directory", str(tmp), str(tex_file)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode != 0 and pass_num == 2:
                print("Aviso: pdflatex devolvió un error. Últimas líneas del registro:")
                print("\n".join(proc.stdout.splitlines()[-40:]))
                return False

        generated = tmp / "informe_tecnico.pdf"
        if generated.exists():
            shutil.copy2(generated, PDF_PATH)
            print(f"PDF profesional generado en: {PDF_PATH}")
            return True
    return False


# ---------------------------------------------------------------------------
# Exportación HTML alternativa (misma identidad visual para navegador)
# ---------------------------------------------------------------------------

def preprocess_kpi_for_html(md_text: str) -> str:
    """Convierte bloques :::kpi ... ::: en tarjetas HTML estilizadas."""
    palette = ["#e52421", "#142d4c", "#0f766e", "#264b77"]

    def repl(match: re.Match) -> str:
        lines = [ln.strip() for ln in match.group(1).splitlines() if ln.strip()]
        cards = []
        for idx, ln in enumerate(lines):
            parts = [p.strip() for p in ln.split("|")]
            val = parts[0] if len(parts) > 0 else ""
            lbl = parts[1] if len(parts) > 1 else ""
            note = parts[2] if len(parts) > 2 else ""
            col = palette[idx % len(palette)]
            note_html = f'<div class="kpi-note">{note}</div>' if note else ""
            cards.append(
                f'<div class="kpi-card" style="border-top: 4px solid {col};">'
                f'<div class="kpi-val" style="color: {col};">{val}</div>'
                f'<div class="kpi-lbl">{lbl}</div>{note_html}</div>'
            )
        return '\n<div class="kpi-grid">' + "".join(cards) + "</div>\n"

    return re.sub(r"(?ms)^:::kpi\s*\n(.*?)\n:::\s*$", repl, md_text)


CSS_ACADEMICO = """
@page {
    size: A4;
    margin: 20mm 18mm 20mm 18mm;
}
body {
    font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
    color: #1f2937;
    line-height: 1.55;
    font-size: 10pt;
    max-width: 840px;
    margin: 0 auto;
    padding: 24px;
    background: #ffffff;
}
.ue-banner {
    background: #142d4c;
    color: #ffffff;
    padding: 20px 26px;
    border-bottom: 5px solid #e52421;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 24px;
    border-radius: 6px 6px 0 0;
}
.ue-banner img {
    height: 48px;
    margin: 0;
}
h1 {
    color: #142d4c;
    font-size: 22pt;
    margin: 10px 0 6px 0;
    border-left: 6px solid #e52421;
    padding-left: 14px;
}
h2 {
    color: #142d4c;
    font-size: 13.5pt;
    margin-top: 22px;
    margin-bottom: 8px;
    border-bottom: 2px solid #e52421;
    padding-bottom: 4px;
    page-break-after: avoid;
}
h3 {
    color: #264b77;
    font-size: 11.2pt;
    margin-top: 14px;
    margin-bottom: 4px;
    border-left: 4px solid #e52421;
    padding-left: 8px;
    page-break-after: avoid;
}
p, li {
    text-align: justify;
}
.kpi-grid {
    display: flex;
    gap: 10px;
    margin: 14px 0;
}
.kpi-card {
    flex: 1;
    background: #fafbfd;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 10px 8px;
    text-align: center;
}
.kpi-val {
    font-size: 14pt;
    font-weight: 700;
}
.kpi-lbl {
    font-size: 8.2pt;
    font-weight: 700;
    color: #142d4c;
    margin-top: 2px;
}
.kpi-note {
    font-size: 7.3pt;
    color: #475569;
    margin-top: 2px;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0;
    font-size: 8.8pt;
    border-radius: 6px;
    overflow: hidden;
    page-break-inside: avoid;
}
th {
    background-color: #142d4c;
    color: #ffffff;
    font-weight: 600;
    padding: 7px 8px;
    text-align: left;
}
td {
    padding: 6px 8px;
    border-bottom: 1px solid #cbd5e1;
}
tr:nth-child(even) td {
    background-color: #f3f6fb;
}
img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 8px auto;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 3px;
}
blockquote {
    background: #fff6f5;
    border-left: 4px solid #e52421;
    border-radius: 0 5px 5px 0;
    margin: 12px 0;
    padding: 9px 14px;
    color: #475569;
    font-size: 9.2pt;
}
code {
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    font-family: 'Consolas', 'Liberation Mono', monospace;
    font-size: 8.8pt;
}
@media print {
    body {
        max-width: 100%;
        padding: 0;
    }
}
"""


def export_html(md_text: str) -> None:
    import markdown

    md_proc = preprocess_kpi_for_html(md_text)
    cuerpo_html = markdown.markdown(
        md_proc,
        extensions=["tables", "fenced_code", "sane_lists"]
    )
    logo_html = '<img src="assets/logo_ue.png" alt="Logo UE" style="border:none;padding:0;">' if LOGO_PATH.exists() else ""
    banner = (
        '<div class="ue-banner">'
        '<div><div style="font-size:16pt;font-weight:700;">UNIVERSIDAD EUROPEA</div>'
        '<div style="font-size:9.5pt;color:#dce6f2;">Máster Universitario en Inteligencia Artificial</div></div>'
        f"{logo_html}</div>"
    )
    documento = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="utf-8">
    <title>Informe Técnico — Diabetes Prediction Challenge (Universidad Europea)</title>
    <style>{CSS_ACADEMICO}</style>
</head>
<body>
{banner}
{cuerpo_html}
</body>
</html>
"""
    HTML_PATH.write_text(documento, encoding="utf-8")
    print(f"HTML generado correctamente en: {HTML_PATH}")
    print("Ábrelo en tu navegador y usa Ctrl+P -> 'Guardar como PDF' para exportar.")


def main() -> None:
    texto_md = MD_PATH.read_text(encoding="utf-8")
    force_html = "--html" in sys.argv[1:]

    if not force_html and compile_pdf(texto_md):
        return

    if not force_html:
        print("No se encontró pdflatex; generando versión HTML con la misma identidad visual...")
    export_html(texto_md)


if __name__ == "__main__":
    main()

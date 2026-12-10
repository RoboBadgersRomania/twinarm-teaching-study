"""S8: the compiled paper checked against the ICE 2027 rules and this repository's rules (build.py runs it).

    python check_paper.py [--paper DIR] [--terms FILE]

FAIL (the build stops):
  * refs.bib: every entry cited, every citation in refs.bib, every year >= 2022; the bibliography in order of first
    citation (IEEEtran, unsorted);
  * main.log: no undefined reference or citation, no LaTeX error, no overfull box, no pending rerun;
  * at most 9 pages, A4, at most 7000 words counted on the PDF text (captions, tables and references included);
  * every font embedded, none Type 3; no author in the PDF metadata;
  * the abstract without formulas or symbols; the section titles the call asks for;
  * no promise phrasing ("not yet tested", "will be measured", ...) and no placeholder (TODO, ??);
  * American spelling (IEEE);
  * no term from the out-of-scope list (one regular expression per line in private/out_of_scope.txt, which stays
    out of git; without that file the check is skipped with a warning);
  * nothing synthetic: no file under the paper folder and no word in the PDF that says synthetic, no path to
    synthetic data, every results CSV with synthetic = 0;
  * no local path (a user's home folder) in main.tex or the PDF; no EXIF block in a raster figure;
  * README.md is the only tracked Markdown file.
WARN (printed, the build goes on): no generative-AI statement found; a PDF title in the metadata; e-mail addresses
outside the author block.
"""
import argparse
import re
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_PAGES, MAX_WORDS, MIN_YEAR = 9, 7000, 2022
FORBIDDEN = [r"not yet (tested|implemented|measured)", r"\buntested\b", r"\bnot implemented\b",
             r"future measurements?", r"will be (measured|tested|evaluated|validated)",
             r"remains? to be (measured|tested|validated)"]
PLACEHOLDERS = [r"\bTODO\b", r"\bFIXME\b", r"\bXXX\b", r"\?\?"]   # case-sensitive
TERMS = ROOT / "private" / "out_of_scope.txt"
BRITISH = [r"\b(colo|behavio|neighbo|favo|hono|labo)urs?", r"\b(cent|met|fib|lit)re[sd]?\b", r"\bcentring\b",
           r"\bgrey\b", r"\baluminium\b", r"\b(analog|catalog|dialog)ue\b", r"\blicences?\b", r"\bmould",
           r"\b(judge|acknowledge)ments?\b", r"\b(model|label|level|signal|travel|cancel)l(ed|ing)\b",
           r"\b(optim|minim|maxim|normal|digit|visual|initial|synchron|parameter|character|recogn|organ|util"
           r"|standard|real|summar|general|local|serial|discret|categor|stabil|emphas|central|author|custom)"
           r"is(e|ed|es|ing|ation|ations)\b", r"\banalys(e|ed|ing)\b", r"\bprogramme\b", r"\btyres?\b",
           r"\bpractis(e|ed|ing)\b"]
LOCAL_PATH = [r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s)]+", r"(?<![A-Za-z]:)/Users/[^/\s)]+", r"/home/[^/\s)]+"]
SECTIONS = ["Introduction", "Context", "Motivation", "Objectives and Research Question",
            "Existing Theories and Previous Work", "Identified Research Gaps", "Methodology", "Findings",
            "Discussion", "Answering the Research Question", "Match and Contribution", "Conclusion", "Limitations",
            "Contribution", "Future Work"]
SYMBOLS = r"\$|\\\(|\\\[|[\u00b1\u00d7\u00f7\u2264\u2265\u00b0\u00b5\u2248\u2192]|\\(?:pm|times|leq|geq|approx|textdegree)\b"
BUILD_FILES = (".log", ".aux", ".fls", ".fdb_latexmk", ".blg", ".out", ".synctex.gz", ".bbl")


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def fail(self, msg):
        self.errors.append(msg)
        print("FAIL", msg)

    def warn(self, msg):
        self.warnings.append(msg)
        print("WARN", msg)


def no_comments(text):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def tool(*cmd):
    r = subprocess.run(list(cmd), capture_output=True)
    if r.returncode:
        raise SystemExit("%s failed: %s" % (cmd[0], r.stderr.decode("utf-8", "replace").strip()))
    return r.stdout.decode("utf-8", "replace")


def check_bib(rep, tex, paper):
    keys = []
    for e in re.split(r"(?=@\w+\s*\{)", (paper / "refs.bib").read_text(encoding="utf-8")):
        m = re.match(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", e)
        if not m or m.group(1).lower() in ("comment", "string", "preamble"):
            continue
        keys.append(m.group(2))
        y = re.search(r"\byear\s*=\s*[{\"]?\s*(\d{4})", e, flags=re.I)
        if not y:
            rep.fail("refs.bib '%s' has no year" % m.group(2))
        elif int(y.group(1)) < MIN_YEAR:
            rep.fail("refs.bib '%s' is from %s (only %d onward)" % (m.group(2), y.group(1), MIN_YEAR))
    cites = [k.strip() for g in re.findall(r"\\cite[pt]?\*?(?:\[[^\]]*\])?\{([^}]*)\}", tex) for k in g.split(",")]
    for k in keys:
        if k not in cites:
            rep.fail("refs.bib '%s' is never cited" % k)
    for k in sorted(set(cites) - set(keys)):
        rep.fail("cited key '%s' is not in refs.bib" % k)
    bbl = paper / "main.bbl"
    if bbl.exists():
        order = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bbl.read_text(encoding="utf-8"))
        if order != list(dict.fromkeys(cites)):
            rep.fail("the bibliography is not in the order of first citation")
    elif keys:
        rep.fail("main.bbl not found (build the paper first)")
    print("citations: %d, entries: %d" % (len(cites), len(keys)))


def check_log(rep, paper):
    log = (paper / "main.log").read_text(encoding="latin-1")
    for pat, what in ((r"undefined", "an undefined reference or citation"), (r"^! ", "a LaTeX error"),
                      (r"Overfull \\hbox", "an overfull box"), (r"Rerun to get", "a pending rerun")):
        if re.search(pat, log, flags=re.M):
            rep.fail("main.log has " + what)


def fonts(pdf):
    """pdffonts' table, split by the widths of its dashed line: (name, type, embedded) per font."""
    lines = tool("pdffonts", str(pdf)).splitlines()
    if len(lines) < 2:
        return []
    spans = [(m.start(), m.end()) for m in re.finditer(r"-+", lines[1])]
    col = lambda line, k: line[spans[k][0]:spans[k][1] + 1].strip()
    return [(col(line, 0), col(line, 1), col(line, 3)) for line in lines[2:]]


def streams(data):
    """The PDF's bytes with its Flate streams inflated, where local paths and file names would show."""
    out = [data]
    for st in re.findall(rb"stream\r?\n(.*?)endstream", data, flags=re.S):
        try:
            out.append(zlib.decompressobj().decompress(st))
        except zlib.error:
            pass
    return b"\n".join(out).decode("latin-1")


def check_pdf(rep, pdf):
    info = tool("pdfinfo", str(pdf))
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    size = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info)
    if pages > MAX_PAGES:
        rep.fail("%d pages > %d" % (pages, MAX_PAGES))
    if size and (abs(float(size.group(1)) - 595.28) > 1 or abs(float(size.group(2)) - 841.89) > 1):
        rep.fail("the page is %s x %s pt, not A4" % size.groups())
    author = re.search(r"^Author:\s*(.*)$", info, flags=re.M)
    if author and author.group(1).strip():
        rep.fail("the PDF metadata names an author: " + author.group(1).strip())
    title = re.search(r"^Title:\s*(.*)$", info, flags=re.M)
    if title and title.group(1).strip():
        rep.warn("the PDF metadata has a title: " + title.group(1).strip())
    text = tool("pdftotext", "-enc", "UTF-8", str(pdf), "-")
    words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-.,/%'\u00b0]*", text))
    print("pages: %d (max %d), words in the PDF: %d (max %d)" % (pages, MAX_PAGES, words, MAX_WORDS))
    if words > MAX_WORDS:
        rep.fail("%d words > %d" % (words, MAX_WORDS))
    if re.search(r"synthetic", text, flags=re.I):
        rep.fail("the PDF text says 'synthetic' (synthetic data never reaches the paper)")
    for name, kind, emb in fonts(pdf):
        if kind == "Type 3":
            rep.fail("Type 3 font in the PDF: " + name)
        elif emb != "yes":
            rep.fail("font not embedded: " + name)
    raw = streams(pdf.read_bytes()) + "\n" + text
    for pat in LOCAL_PATH:
        for hit in sorted(set(re.findall(pat, raw))):
            rep.fail("the PDF contains a local path: " + hit)


def load_terms(path):
    """The out-of-scope patterns, one per line ('#' starts a comment); None when the file is missing."""
    path = Path(path)
    if not path.exists():
        return None
    lines = (ln.split("#", 1)[0].strip() for ln in path.read_text(encoding="utf-8").splitlines())
    return [ln for ln in lines if ln]


def check_text(rep, tex, terms):
    flat = re.sub(r"\s+", " ", tex)
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    if not m:
        rep.fail("no abstract")
    else:
        sym = sorted(set(re.findall(SYMBOLS, m.group(1))))
        if sym:
            rep.fail("the abstract has formulas or symbols: " + " ".join(sym))
    heads = [re.sub(r"\s+", " ", h).strip().lower()
             for h in re.findall(r"\\(?:(?:sub)*section|paragraph)\*?\{([^}]*)\}", tex)]
    for s in SECTIONS:
        if not any(h.startswith(s.lower()) for h in heads):
            rep.fail("no section or subsection titled '%s'" % s)
    if not re.search(r"generative (AI|artificial intelligence)|large language model", flat, flags=re.I):
        rep.warn("no generative-AI statement found (Methodology)")
    for pat in FORBIDDEN:
        if re.search(pat, flat, flags=re.I):
            rep.fail("promise phrasing: " + pat)
    for pat in PLACEHOLDERS:
        if re.search(pat, flat):
            rep.fail("placeholder left in the text: " + pat)
    if terms is None:
        rep.warn("no out-of-scope term list (%s), that check was skipped" % TERMS.relative_to(ROOT).as_posix())
    for pat in terms or []:
        hit = re.search(pat, flat, flags=re.I)
        if hit:
            rep.fail("out-of-scope term: '%s'" % hit.group(0))
    british = sorted({x.group(0) for pat in BRITISH for x in re.finditer(pat, flat, flags=re.I)})
    if british:
        rep.fail("British spelling (use American, IEEE): " + ", ".join(british))
    authors = " ".join(re.findall(r"\\IEEEauthorblockA\{(.*?)\}\s*(?:\\and|\\IEEEauthorblockN|\})", tex, flags=re.S))
    for mail in sorted(set(re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", tex))):
        if mail not in authors:
            rep.warn("e-mail address outside the author block: " + mail)
    for pat in LOCAL_PATH:
        for hit in sorted(set(re.findall(pat, tex))):
            rep.fail("main.tex contains a local path: " + hit)


def check_files(rep, paper, tex):
    for f in sorted(paper.rglob("*")):
        if not f.is_file() or f.name.endswith(BUILD_FILES) or f.name == "main.pdf":
            continue
        rel = f.relative_to(paper).as_posix()
        if "synthetic" in rel.lower():
            rep.fail("synthetic file in the paper folder: " + rel)
            continue
        if f.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".tex", ".csv", ".json", ".svg", ".eps"):
            if b"SYNTHETIC" in f.read_bytes():
                rep.fail("%s says SYNTHETIC (drawn or built from synthetic data)" % rel)
        if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            from PIL import Image
            with Image.open(f) as im:
                ex = im.getexif()
                if len(ex):
                    rep.fail("%s has %s metadata (strip it)" % (rel, "EXIF with GPS" if 0x8825 in ex else "EXIF"))
    for path in re.findall(r"\\(?:input|include|includegraphics)(?:\[[^\]]*\])?\{([^}]*)\}", tex):
        if "synthetic" in path.lower():
            rep.fail("main.tex reads a synthetic file: " + path)
    results = ROOT / "results"
    for f in sorted(results.glob("*.csv")) if results.is_dir() else []:
        rows = f.read_text(encoding="utf-8").splitlines()
        cols = rows[0].split(",") if rows else []
        if "synthetic" in cols:
            k = cols.index("synthetic")
            if any(r.split(",")[k:k + 1] == ["1"] for r in rows[1:]):
                rep.fail("results/%s has synthetic rows" % f.name)


def check_repo(rep):
    r = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    md = [f for f in r.stdout.split() if f.lower().endswith(".md")]
    if md and md != ["README.md"]:
        rep.fail("tracked Markdown files besides README.md: %s" % md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", default=str(ROOT / "paper"))
    ap.add_argument("--terms", default=str(TERMS), help="the out-of-scope term list")
    a = ap.parse_args(argv)
    paper = Path(a.paper)
    if not (paper / "main.tex").exists():
        raise SystemExit("no main.tex in %s" % paper)
    rep = Report()
    tex = no_comments((paper / "main.tex").read_text(encoding="utf-8"))
    check_bib(rep, tex, paper)
    check_log(rep, paper)
    check_pdf(rep, paper / "main.pdf")
    check_text(rep, tex, load_terms(a.terms))
    check_files(rep, paper, tex)
    check_repo(rep)
    print(("OK" if not rep.errors else "%d problem(s)" % len(rep.errors)) +
          (", %d warning(s)" % len(rep.warnings) if rep.warnings else ""))
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    sys.exit(main())

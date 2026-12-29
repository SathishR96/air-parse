"""
office_to_images.py - turn DOCX / DOC / PPTX / PPT / PDF into one PNG per page,
using the Microsoft Office already installed on a Windows laptop.

    office file --Word/PowerPoint--> PDF --pdfium--> page_0001.png ... --> Nemotron Parse

Install (WINDOWS Python 3.11+, not Python inside WSL)
    pip install pywin32 pypdfium2 pillow

CLI
    python office_to_images.py report.docx old.doc deck.pptx scan.pdf -o page_images
    python office_to_images.py C:\\docs -o page_images          # every supported file in a folder

Library
    from office_to_images import document_to_images
    result = document_to_images(r"C:\\docs\\report.docx", "page_images")
    for page in result.pages:
        run_nemotron_parse(page.image_path)      # your existing function

Convert one document at a time: PowerPoint only ever runs as a single instance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import pypdfium2 as pdfium

WORD_EXTS = {".docx", ".doc"}
POWERPOINT_EXTS = {".pptx", ".ppt"}
SUPPORTED_EXTS = {".pdf"} | WORD_EXTS | POWERPOINT_EXTS

ZIP_MAGIC = b"PK\x03\x04"
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

# Office constants (from the Word / PowerPoint object models)
MSO_TRUE, MSO_FALSE = -1, 0
MSO_DISABLE_MACROS = 3        # msoAutomationSecurityForceDisable
WD_EXPORT_PDF = 17            # wdExportFormatPDF
WD_EXPORT_CONTENT = 0         # wdExportDocumentContent: no comments or markup
PP_ALERTS_NONE = 1            # ppAlertsNone
PP_SAVE_AS_PDF = 32           # ppSaveAsPDF

CHILD_FLAG = "--office-child"
RENDER_VERSION = 3            # bump when rendering changes, so old cache is ignored


class ConversionError(RuntimeError):
    """The document could not be converted. The message says why."""


@dataclass(frozen=True, slots=True)
class RenderConfig:
    dpi: int = 200            # upper bound on resolution
    max_width: int = 1648     # pixel box the page must fit in (Nemotron Parse limit)
    max_height: int = 2048
    timeout_s: int = 180      # per document, for Word / PowerPoint


@dataclass(frozen=True, slots=True)
class PageImage:
    page_number: int          # 1-based; equals the slide number for decks
    image_path: str
    width_px: int
    height_px: int
    width_pt: float           # PDF size: use it to map boxes back to the page
    height_pt: float


@dataclass(frozen=True, slots=True)
class DocumentImages:
    source: str
    source_sha256: str
    pdf_path: str
    pages: list[PageImage]


# --------------------------------------------------------------------------
# Input checks: fail early with a clear reason, before starting Office
# --------------------------------------------------------------------------
def _check_input(src: Path) -> None:
    ext = src.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ConversionError(f"{src.name}: unsupported type '{ext}'")
    if not src.is_file():
        raise ConversionError(f"{src}: file not found")
    with src.open("rb") as fh:
        head = fh.read(1024)
    if not head:
        raise ConversionError(f"{src.name}: file is empty")
    # An encrypted .docx/.pptx is an OLE container, not a ZIP.
    if ext in {".docx", ".pptx"} and not head.startswith(ZIP_MAGIC):
        if head.startswith(OLE_MAGIC):
            raise ConversionError(
                f"{src.name}: encrypted (password or rights protection), "
                "or an old .doc/.ppt that was renamed")
        raise ConversionError(f"{src.name}: not a valid {ext} file")
    if ext == ".pdf" and b"%PDF-" not in head:
        raise ConversionError(f"{src.name}: not a valid PDF")


# --------------------------------------------------------------------------
# Step 1a: code that talks to Office. Runs in a CHILD process, because a COM
# call blocks forever if Office opens a hidden dialog, and a blocked call
# cannot be cancelled from inside the same process.
# --------------------------------------------------------------------------
def _pids(image_name: str) -> set[int]:
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {image_name}", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True, errors="replace").stdout
    return {int(row[1]) for row in csv.reader(out.splitlines()) if len(row) > 1 and row[1].isdigit()}


def _start_office(prog_id: str, image_name: str, pid_file: Path):
    import win32com.client as win32

    before = _pids(image_name)
    app = win32.DispatchEx(prog_id)
    new = _pids(image_name) - before
    # Record the process only when it is certainly ours, so a timeout can never
    # kill a Word or PowerPoint window the user is working in.
    if len(new) == 1:
        pid_file.write_text(str(new.pop()), "ascii")
    return app


# Arguments are passed by position: late-bound COM does not reliably accept
# keyword arguments.
def _word_to_pdf(src: str, dst: str, pid_file: Path) -> None:
    app = _start_office("Word.Application", "WINWORD.EXE", pid_file)  # always a new instance
    try:
        app.Visible = False
        app.DisplayAlerts = 0
        app.AutomationSecurity = MSO_DISABLE_MACROS
        # FileName, ConfirmConversions, ReadOnly, AddToRecentFiles, PasswordDocument.
        # The dummy password is ignored for normal files; for a protected file it
        # causes an error instead of a hidden password prompt.
        doc = app.Documents.Open(src, False, True, False, "no-password")
        try:
            # OutputFileName, Format, OpenAfterExport, OptimizeFor, Range, From, To, Item
            doc.ExportAsFixedFormat(dst, WD_EXPORT_PDF, False, 0, 0, 1, 1, WD_EXPORT_CONTENT)
        finally:
            doc.Close(0)      # 0 = do not save
    finally:
        app.Quit(0)


def _powerpoint_to_pdf(src: str, dst: str, pid_file: Path) -> int:
    # If PowerPoint is already open, this joins the user's running instance.
    app = _start_office("PowerPoint.Application", "POWERPNT.EXE", pid_file)
    old_alerts, old_security = app.DisplayAlerts, app.AutomationSecurity
    try:
        app.DisplayAlerts = PP_ALERTS_NONE
        app.AutomationSecurity = MSO_DISABLE_MACROS
        # FileName, ReadOnly, Untitled, WithWindow
        deck = app.Presentations.Open(src, MSO_TRUE, MSO_FALSE, MSO_FALSE)
        try:
            count = deck.Slides.Count
            # Unhide in memory so page N is always slide N. The file is read-only.
            for i in range(1, count + 1):
                deck.Slides(i).SlideShowTransition.Hidden = MSO_FALSE
            deck.SaveAs(dst, PP_SAVE_AS_PDF)
        finally:
            deck.Saved = MSO_TRUE     # no "save changes?" question
            deck.Close()
        return count
    finally:
        app.DisplayAlerts, app.AutomationSecurity = old_alerts, old_security
        if app.Presentations.Count == 0:      # never close the user's open decks
            app.Quit()


def _child_main(src: str, dst: str, state_dir: str) -> int:
    state = Path(state_dir)
    report: dict[str, object] = {}
    try:
        try:
            import win32com.client  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("pywin32 is missing. Use Windows Python (not WSL) and run: "
                               "pip install pywin32") from exc
        pid_file = state / "office.pid"
        if Path(src).suffix.lower() in WORD_EXTS:
            _word_to_pdf(src, dst, pid_file)
        else:
            report["slides"] = _powerpoint_to_pdf(src, dst, pid_file)
    except Exception as exc:
        # com_error keeps the readable text in excepinfo[2]
        info = getattr(exc, "excepinfo", None)
        report["error"] = (info[2] if info and len(info) > 2 and info[2] else None) or str(exc) or repr(exc)
    # A file, not stdout: Windows console encodings break on non-English text.
    (state / "report.json").write_text(json.dumps(report), "utf-8")
    return 1 if "error" in report else 0


# --------------------------------------------------------------------------
# Step 1b: parent side - start the child, enforce the timeout, verify the PDF
# --------------------------------------------------------------------------
def office_to_pdf(src: Path, dest_pdf: Path, state_dir: Path, timeout_s: int) -> int | None:
    """Create dest_pdf. Returns the slide count for decks, None for Word files."""
    cmd = [sys.executable, str(Path(__file__).resolve()), CHILD_FLAG,
           str(src), str(dest_pdf), str(state_dir)]
    child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        child.wait(timeout=timeout_s)
    except BaseException as exc:              # timeout or Ctrl+C: clean up both processes
        child.kill()
        child.wait()
        pid_file = state_dir / "office.pid"
        if pid_file.is_file():
            subprocess.run(["taskkill", "/PID", pid_file.read_text("ascii"), "/T", "/F"],
                           capture_output=True)
        if isinstance(exc, subprocess.TimeoutExpired):
            raise ConversionError(
                f"{src.name}: Office did not finish in {timeout_s}s. It may be waiting on a "
                "hidden dialog (password, repair, sign-in): open the file by hand once") from None
        raise

    try:
        report = json.loads((state_dir / "report.json").read_text("utf-8"))
    except (OSError, ValueError):
        raise ConversionError(f"{src.name}: converter process crashed (exit {child.returncode})") from None
    if "error" in report:
        raise ConversionError(f"{src.name}: {report['error']}")
    if not dest_pdf.is_file() or dest_pdf.stat().st_size == 0:
        raise ConversionError(f"{src.name}: Office reported success but wrote no PDF")
    return report.get("slides")


# --------------------------------------------------------------------------
# Step 2: PDF -> PNG
# --------------------------------------------------------------------------
def pdf_to_images(pdf_path: Path, out_dir: Path, cfg: RenderConfig) -> list[PageImage]:
    pages: list[PageImage] = []
    try:
        pdf = pdfium.PdfDocument(pdf_path)
    except pdfium.PdfiumError as exc:
        raise ConversionError(f"cannot open PDF, it may be damaged or password-protected ({exc})") from exc
    try:
        for index in range(len(pdf)):          # one page in memory at a time
            page = pdf[index]
            w_pt, h_pt = page.get_size()
            # Render once at the final size. Rendering big and shrinking later
            # costs more and blurs small text.
            scale = min(cfg.dpi / 72, cfg.max_width / w_pt, cfg.max_height / h_pt)
            bitmap = page.render(scale=scale)
            image = bitmap.to_pil().convert("RGB")
            # pdfium rounds sizes up, so the box can be exceeded by one pixel.
            image = image.crop((0, 0, min(image.width, cfg.max_width), min(image.height, cfg.max_height)))
            path = out_dir / f"page_{index + 1:04d}.png"
            image.save(path, compress_level=1)  # lossless; low level is faster
            pages.append(PageImage(index + 1, str(path), image.width, image.height,
                                   round(w_pt, 2), round(h_pt, 2)))
            bitmap.close()
            page.close()
    finally:
        pdf.close()
    if not pages:
        raise ConversionError("document has no pages")
    return pages


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()   # Python 3.11+


def _load_cached(final_dir: Path) -> DocumentImages | None:
    try:
        data = json.loads((final_dir / "manifest.json").read_text("utf-8"))
        pages = [PageImage(**p) for p in data.pop("pages")]
        result = DocumentImages(**data, pages=pages)
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return result if all(Path(p.image_path).is_file() for p in pages) else None


def _rename_with_retry(src: Path, dst: Path) -> None:
    # On Windows, antivirus often holds new files open for a moment.
    for attempt in range(6):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.2 * 2 ** attempt)


def document_to_images(src: str | Path, out_root: str | Path,
                       cfg: RenderConfig = RenderConfig()) -> DocumentImages:
    """Convert one document. Same content + same config returns the cached result."""
    src, out_root = Path(src).resolve(), Path(out_root).resolve()   # Office needs full paths
    _check_input(src)
    digest = _sha256(src)
    ext = src.suffix.lower()
    key = hashlib.sha256(
        f"{digest}|{ext}|{cfg.dpi}|{cfg.max_width}|{cfg.max_height}|{RENDER_VERSION}".encode()
    ).hexdigest()[:12]
    final_dir = out_root / f"{src.stem.strip()}_{key}"
    if cached := _load_cached(final_dir):
        return cached

    # Build in a temp folder and rename at the end, so a crash never leaves a
    # half-finished folder that looks complete.
    work = out_root / f".work_{uuid.uuid4().hex[:12]}"
    state = work / "state"
    state.mkdir(parents=True)
    try:
        pdf_path = work / "document.pdf"
        slides = None
        if ext == ".pdf":
            shutil.copyfile(src, pdf_path)
        else:
            slides = office_to_pdf(src, pdf_path, state, cfg.timeout_s)
        try:
            pages = pdf_to_images(pdf_path, work, cfg)
        except ConversionError as exc:
            raise ConversionError(f"{src.name}: {exc}") from exc
        if slides is not None and slides != len(pages):
            raise ConversionError(f"{src.name}: has {slides} slides but {len(pages)} pages were rendered")
        shutil.rmtree(state, ignore_errors=True)

        result = DocumentImages(
            source=str(src), source_sha256=digest, pdf_path=str(final_dir / "document.pdf"),
            pages=[PageImage(**{**asdict(p), "image_path": str(final_dir / Path(p.image_path).name)})
                   for p in pages],
        )
        (work / "manifest.json").write_text(
            json.dumps(asdict(result), indent=2, ensure_ascii=False), "utf-8")
        if final_dir.exists():                  # incomplete leftovers
            shutil.rmtree(final_dir)
        _rename_with_retry(work, final_dir)
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _expand(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        if item.is_dir():       # "~$name.docx" files are Word's lock files, not documents
            files += sorted(p for p in item.iterdir()
                            if p.suffix.lower() in SUPPORTED_EXTS and not p.name.startswith("~$"))
        else:
            files.append(item)
    return files


def main() -> int:
    for stream in (sys.stdout, sys.stderr):     # non-English names on old consoles
        stream.reconfigure(errors="replace")
    d = RenderConfig()
    ap = argparse.ArgumentParser(description="DOCX/DOC/PPTX/PPT/PDF to page images via Microsoft Office")
    ap.add_argument("inputs", nargs="+", type=Path, help="files or folders")
    ap.add_argument("-o", "--out", type=Path, default=Path("page_images"))
    ap.add_argument("--dpi", type=int, default=d.dpi)
    ap.add_argument("--max-width", type=int, default=d.max_width)
    ap.add_argument("--max-height", type=int, default=d.max_height)
    ap.add_argument("--timeout", type=int, default=d.timeout_s)
    a = ap.parse_args()
    cfg = RenderConfig(a.dpi, a.max_width, a.max_height, a.timeout)

    files = _expand(a.inputs)
    if not files:
        print("No supported files found", file=sys.stderr)
        return 1
    failed = 0
    for file in files:
        try:
            r = document_to_images(file, a.out, cfg)
            print(f"OK    {file.name}: {len(r.pages)} pages -> {Path(r.pdf_path).parent}", flush=True)
        except Exception as exc:                # one bad file must not stop the batch
            failed += 1
            kind = "" if isinstance(exc, ConversionError) else f"{file.name}: {type(exc).__name__}: "
            print(f"FAIL  {kind}{exc}", file=sys.stderr, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == CHILD_FLAG:
        raise SystemExit(_child_main(*sys.argv[2:]))
    raise SystemExit(main())

"""
Convert DOCX / DOC / PPTX / PPT to PDF with the installed Microsoft Office.

    pip install pywin32          (Windows Python, not WSL)
    python office_to_pdf.py report.docx old.doc deck.pptx -o pdfs
"""
import argparse
import sys
from pathlib import Path

import win32com.client as win32

WORD_EXTS = {".docx", ".doc"}
POWERPOINT_EXTS = {".pptx", ".ppt"}


def word_to_pdf(src: Path, dst: Path) -> None:
    app = win32.DispatchEx("Word.Application")      # separate from any open Word window
    try:
        app.Visible = False
        app.DisplayAlerts = 0
        app.AutomationSecurity = 3                  # block macros
        # path, confirm conversion, read-only, add to recent files, password
        # (the dummy password makes protected files fail instead of asking)
        doc = app.Documents.Open(str(src), False, True, False, "no-password")
        try:
            # 17 = PDF; the last 0 = no comments or tracked-change marks
            doc.ExportAsFixedFormat(str(dst), 17, False, 0, 0, 1, 1, 0)
        finally:
            doc.Close(0)                            # don't save
    finally:
        app.Quit(0)


def powerpoint_to_pdf(src: Path, dst: Path) -> None:
    app = win32.DispatchEx("PowerPoint.Application")  # joins PowerPoint if already open
    old_security = app.AutomationSecurity
    try:
        app.AutomationSecurity = 3
        deck = app.Presentations.Open(str(src), -1, 0, 0)   # read-only, no window
        try:
            for i in range(1, deck.Slides.Count + 1):       # keep hidden slides in the PDF
                deck.Slides(i).SlideShowTransition.Hidden = 0
            deck.SaveAs(str(dst), 32)                       # 32 = PDF
        finally:
            deck.Saved = -1
            deck.Close()
    finally:
        app.AutomationSecurity = old_security
        if app.Presentations.Count == 0:            # don't close the user's open decks
            app.Quit()


def convert_to_pdf(src: str | Path, out_dir: str | Path) -> Path:
    src, out_dir = Path(src).resolve(), Path(out_dir).resolve()   # Office needs full paths
    ext = src.suffix.lower()
    if ext not in WORD_EXTS | POWERPOINT_EXTS:
        raise ValueError(f"unsupported file type: {ext}")
    if not src.is_file():
        raise FileNotFoundError(src)
    dst = out_dir / f"{src.stem}.pdf"
    if dst.exists():
        raise FileExistsError(f"{dst} already exists")
    out_dir.mkdir(parents=True, exist_ok=True)
    (word_to_pdf if ext in WORD_EXTS else powerpoint_to_pdf)(src, dst)
    return dst


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("-o", "--out", default="pdfs")
    args = parser.parse_args()
    failed = False
    for file in args.files:
        try:
            print("OK  ", convert_to_pdf(file, args.out))
        except Exception as exc:                    # one bad file must not stop the rest
            failed = True
            print("FAIL", file, "-", exc)
    sys.exit(failed)

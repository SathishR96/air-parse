from pathlib import Path
import win32com.client as win32

def office_to_pdf(src: str, dst: str) -> None:
    src, dst = str(Path(src).resolve()), str(Path(dst).resolve())  # Office needs full paths
    if Path(src).suffix.lower() in {".docx", ".doc"}:
        app = win32.DispatchEx("Word.Application")
        try:
            app.DisplayAlerts = 0
            app.AutomationSecurity = 3               # block macros
            doc = app.Documents.Open(src, False, True)   # read-only
            doc.ExportAsFixedFormat(dst, 17)         # 17 = PDF
            doc.Close(0)                             # 0 = don't save
        finally:
            app.Quit()
    else:
        app = win32.DispatchEx("PowerPoint.Application")
        try:
            app.AutomationSecurity = 3
            deck = app.Presentations.Open(src, True, False, False)  # read-only, no window
            deck.SaveAs(dst, 32)                     # 32 = PDF
            deck.Close()
        finally:
            if app.Presentations.Count == 0:         # don't close the user's open decks
                app.Quit()

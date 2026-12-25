# NUTSSTUDIO Developer Guide

The game-developer guide is an A4 PDF for the current engine, including the sparse 3D SDF terrain sculpting workflow.

- `NUTSSTUDIO_Game_Developer_Guide.pdf` — the published guide.
- `NUTSSTUDIO_Game_Developer_Guide.html` — editable source (HTML + embedded CSS).
- `images/` — screenshots used by the guide.

## Edit and regenerate

Edit the HTML source, then print it to PDF with headless Chrome:

```powershell
& "C:\Program Files\Google\Chrome\Application\chrome.exe" `
  --headless=new --disable-gpu --no-pdf-header-footer `
  --print-to-pdf="docs\NUTSSTUDIO_Game_Developer_Guide.pdf" `
  "file:///C:/Users/legen/Desktop/NUTSENGINE/docs/NUTSSTUDIO_Game_Developer_Guide.html"
```

On this machine Chrome is installed at:

```text
C:\Program Files\Google\Chrome\Application\chrome.exe
```

The document uses fixed A4 `.sheet` sections, so each section is one page. After editing:

1. Regenerate the PDF.
2. Verify it is still 20 pages and inspect the rendered pages for clipped content.
3. Keep `docs/images/` in sync if the editor screenshots change.

The guide deliberately stays short. Future chapters can be added as new `.sheet` sections and the table of contents/page numbers updated.

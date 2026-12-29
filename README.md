# docparser

Converts PDF (native or scanned), DOCX and PPTX files to layout-preserving Markdown using two
vLLM endpoints: Nemotron 3.5 Parse for layout and text, Gemma 4 for tables, images and
formatting review.

## Setup

1. `pip install -e .` (Python 3.11+). DOCX and PPTX also need LibreOffice.
2. Copy `.env.example` to `.env` and set both endpoint URLs and model names.
3. `docparser report.pdf slides.pptx some_folder -o output`

Exit codes: 0 success, 1 a document failed, 2 setup problem. Logs go to `logs/docparser.log`.

## Server notes

- Gemma must be the instruction-tuned checkpoint (`google/gemma-4-E2B-it`).
- For dense tables and charts, raise Gemma's image detail at launch:
  `--mm-processor-kwargs '{"max_soft_tokens": 1120}'` (the default is 280).
- Gemma's `--max-model-len` must hold the image, the prompt and `DOCPARSER_GEMMA_MAX_TOKENS`
  (6000). 16384 is a sensible minimum.

## Project structure

```text
src/docparser/
  cli.py           command line entry point
  pipeline.py      DocumentParser, which runs all stages
  core/            config, logging, exceptions, shared schemas
  clients/         vLLM base client, Nemotron and Gemma clients
  ingestion/       Office conversion and PDF page loading
  processing/      layout, tables, visuals, formatting review
  rendering/       Markdown output
tests/
  unit/            one file per module, no network
  integration/     full pipeline against a mock vLLM server
```

## Pipeline

| Step | Module | What happens |
| --- | --- | --- |
| 1 | `ingestion/` | Office files become PDF; pages become images; embedded text is read |
| 2 | `clients/nemotron.py` | Page image in; ordered elements with class, bbox and text out |
| 3 | `processing/layout.py` | Bboxes give columns, alignment and indents; missed content is recovered |
| 4 | `processing/flow_shapes.py` | Connected shapes in native pages are grouped into flow charts |
| 5 | `processing/tables.py` | Gemma rebuilds each table; the result is checked against the source text |
| 6 | `processing/visuals.py` | Flow charts become Mermaid, charts become data plus interpretation |
| 7 | `processing/review.py` | Gemma checks indents, alignment, headings, paragraph and page breaks |
| 8 | `rendering/markdown.py` | Everything is placed by bbox and written out |

## Quality checks

Models can misread, so results are checked and problems are written to `warnings` in
`document.json`:

- **Tables:** numbers must match the source exactly, cells must be in the same order as in the
  PDF, and the grid must be complete. A rejected table is retried once with the exact errors,
  then the best of the Gemma and Nemotron versions is used and a picture of it is linked.
- **Charts:** values that are not printed in the chart are marked `~` (native pages only).
- **Flow charts:** boxes missing from the first answer are requested again.
- **Descriptions:** use the caption, section and referring paragraph. If an extraction fails,
  a description is written instead; the original image and its text are always kept.

On scanned pages there is no embedded text, so Gemma can only be compared with Nemotron.

## Output

`output/<name>_<type>/` holds `document.md`, `document.json` (every element with bbox and
warnings), `pages/` (Markdown, image and raw Nemotron output per page) and `assets/` (crops).

## Tests

```text
pip install -e ".[dev]"
python -m unittest discover -s tests -t .
```

Tests use a local mock server, so no GPU endpoint is needed.

# RCA Agent — LLM-only

Generates an in-depth Root Cause Analysis report from an issue description plus a folder of supporting documents. No precedent knowledge base — every fact in the output traces back to the issue and the documents you provide, and the LLM.

Everything — the pipeline, the CLI, and the browser UI — lives in a single file, [rca_pipeline.py](rca_pipeline.py). There is no separate app file and no separate logic path: the UI calls the exact same functions the CLI does. Which mode runs depends only on how you launch the file (see "Usage" below).

## What it does

1. Reads every supporting document (PDF, DOCX, XLSX, TXT, MD, CSV), tagging PDF text with real page numbers as it goes.
2. Decides per document whether it's small enough to send to the LLM in full, or too large and needs to be compressed — that budget is shared across however many documents you provide, so the total prompt never grows without bound.
3. For documents that need compression: splits the text on its own real headings (not arbitrary windows), then scores each section for relevance to the issue using a mix of keyword overlap and a local embedding model (semantic similarity), with extra logic to guarantee coverage across different investigation-relevant themes (incident timeline, technical findings, organizational factors, standards, recommendations).
4. Separately extracts numbers, dates, and table values from the whole document (regex + real table-structure parsing) and carries them through untouched, so a figure can't get lost even if its section wasn't selected.
5. For every section that didn't make the cut, keeps one representative sentence, so nothing is completely invisible to the model.
6. Auto-triages how deep the investigation should go (Level 1/2/3) based on the issue and evidence.
7. The LLM writes the report — problem statement, timeline, root cause, evidence, alternative causes considered (and honestly marked as ruled out / not supported / not evaluated), corrective actions — choosing whichever RCA methodology (5 Whys, Fishbone, Fault Tree, etc.) actually fits.
8. Pulls relevant images out of the source PDFs and assembles everything into the final `.docx`, using the bundled template.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt

copy .env.example .env          # Windows
# cp .env.example .env          # macOS/Linux
# then fill in LLM_API_URL / LLM_BEARER_TOKEN
```

## Usage — command line

```bash
python rca_pipeline.py --issue-file issue.txt --docs path/to/support_docs --output out/RCA_Report.docx --level 3
```

- `--issue "text"` or `--issue-file path.txt` — required
- `--docs <folder>` — required, folder of supporting documents
- `--output <path.docx>` — required
- `--level 1|2|3` — optional; omit to auto-triage

## Usage — browser UI

```bash
streamlit run rca_pipeline.py
```

Running the same file this way (instead of `python rca_pipeline.py ...`) launches the Streamlit UI instead of the CLI — the script detects which mode it's running under automatically. Upload the issue and documents in the browser, review the auto-suggested level, generate, preview, and download — every generated report is also saved automatically into `output/`.

## Try it with the bundled examples

`examples/` has two ready-to-use cases — each has an `issue.txt` (paste its contents into the "Problem brief / description" box) and a `docs/` folder (upload every file inside it as supporting documents):

- `examples/01_tesoro_heat_exchanger_rupture/` — refinery heat exchanger rupture and fire (CSB investigation report as the supporting document).
- `examples/02_ltdp1_crane_load_indicator/` — offshore lift suspended after a crane load indicator discrepancy (two DNV inspection reports as supporting documents).

Same files work with the command line: `--issue-file examples/01_tesoro_heat_exchanger_rupture/issue.txt --docs examples/01_tesoro_heat_exchanger_rupture/docs`.

## Notes

- `RCA_Report_Template.docx` is the Word template every report gets filled into — required, must stay alongside `rca_pipeline.py` (or point `--template` at your own).
- Nothing in `.gitignore` should ever include a real `.env` — only `.env.example` is meant to be committed.

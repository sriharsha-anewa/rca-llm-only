"""Streamlit UI for the LLM-only RCA pipeline: submit incident details,
upload supporting documents, review the auto-triaged RCA level, generate
the report, review, download as an editable Word file. No precedent
knowledge base - the report depends on exactly the issue, the documents,
and the LLM.

Run with:
    ..\\.venv\\Scripts\\python.exe -m streamlit run rca_llm_only/app.py
"""

from __future__ import annotations

import datetime
import pathlib
import re
import tempfile

import streamlit as st

from rca_pipeline import (
    DEFAULT_TEMPLATE,
    LEVEL_INFO,
    MAX_DOCUMENTS,
    MAX_EVIDENCE_CHARS_DIRECT,
    fill_template,
    gather_documents,
    gather_images,
    recommend_level,
    render_evidence_ledger,
    render_measurements_table,
    synthesize_rca,
)

THIS_DIR = pathlib.Path(__file__).resolve().parent
OUTPUT_DIR = THIS_DIR / "output"

st.set_page_config(page_title="RCA Agent — LLM-only", page_icon="🔬", layout="wide")


def _slugify(title: str, fallback: str = "RCA_Report") -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title or "").strip("_")
    return slug[:60] if slug else fallback


def render_report_preview(data: dict) -> None:
    st.subheader(data.get("title", "RCA Report"))

    st.markdown("**1.0 Problem Statement**")
    st.write(data.get("problem_statement", ""))

    st.markdown("**2.0 Incident Description**")
    for line in data.get("incident_description", []):
        st.markdown(f"- {line}")

    st.markdown("**3.0 Recommended Correction**")
    for line in data.get("recommended_correction", []):
        st.markdown(f"- {line}")

    st.markdown("**4.0 Investigation & Methodology**")
    inv = data.get("investigation_methodology", {})
    st.write(inv.get("overview", ""))
    st.markdown("Tools used: " + ", ".join(inv.get("tools_used", [])))
    with st.expander("Data collection, analysis techniques, and findings"):
        st.markdown("**Data Collection**")
        for line in inv.get("data_collection", []):
            st.markdown(f"- {line}")
        st.markdown("**Analysis Tools & Techniques**")
        for line in inv.get("analysis_tools_techniques", []):
            st.markdown(f"- {line}")
        st.markdown("**Data Analysis & Findings**")
        for line in inv.get("data_analysis_findings", []):
            st.markdown(f"- {line}")

    st.markdown("**5.0 Root Cause Identification**")
    rci = data.get("root_cause_identification", {})
    for rc in rci.get("root_causes", []):
        st.markdown(f"- **Root cause:** {rc}")
    for cf in rci.get("contributing_factors", []):
        st.markdown(f"- Contributing factor: {cf}")
    alternatives = rci.get("alternative_causes_considered", [])
    if alternatives:
        st.markdown("**Alternative Causes Considered**")
        for alt in alternatives:
            if isinstance(alt, dict):
                candidate = alt.get("candidate_cause", "Unspecified alternative")
                status = alt.get("status", "Not Evaluated")
                basis = alt.get("basis", "Not specified in source material")
                st.markdown(f"- {candidate} - {status}: {basis}")
            else:
                st.markdown(f"- {alt}")

    st.markdown("**6.0 Corrective Actions**")
    actions = data.get("corrective_actions", [])
    if actions:
        st.table(actions)
    else:
        st.write("None generated.")

    st.markdown("**7.0 Verification of Effectiveness**")
    ver = data.get("verification", {})
    st.markdown("Short-term: " + "; ".join(ver.get("short_term", [])))
    st.markdown("Long-term: " + "; ".join(ver.get("long_term", [])))

    st.markdown("**8.0 Summary & Conclusion**")
    st.write(data.get("summary_conclusion", ""))

    st.markdown("**9.0 Supporting Evidence / Attachments**")
    for line in data.get("supporting_evidence", []):
        st.markdown(f"- {line}")


def _docs_temp_dir() -> pathlib.Path:
    """A temp dir that persists across reruns within a session, so the
    Suggest-Level step and the Generate step can both read the same
    uploaded files without re-writing them from scratch each rerun."""
    if "docs_temp_dir" not in st.session_state:
        st.session_state["docs_temp_dir"] = tempfile.mkdtemp(prefix="rca_llm_only_ui_")
    return pathlib.Path(st.session_state["docs_temp_dir"])


def _write_uploaded_docs(uploaded_files) -> pathlib.Path:
    tmp_path = _docs_temp_dir()
    for existing in tmp_path.glob("*"):
        existing.unlink()
    for f in (uploaded_files or [])[:MAX_DOCUMENTS]:
        (tmp_path / f.name).write_bytes(f.getvalue())
    return tmp_path


def main() -> None:
    st.title("RCA Agent — LLM-only")
    st.caption("No precedent knowledge base. The report depends on exactly the issue, the documents, and the LLM.")

    with st.sidebar:
        st.header("Settings")
        st.caption("LLM provider: NMDC (only supported backend).")
        st.markdown("---")
        st.caption(
            f"A document under {MAX_EVIDENCE_CHARS_DIRECT:,} characters is sent to the LLM in full. "
            "Only a larger document goes through section-aware chunking and relevance selection - "
            "compression is a fallback, not the default."
        )

    st.markdown("### Step 1-2. Incident details and supporting documents")
    issue = st.text_area(
        "Problem brief / description",
        height=140,
        placeholder="On [date], at [location], [problem] occurred resulting in [impact]...",
    )

    uploaded_files = st.file_uploader(
        f"Supporting documents (max {MAX_DOCUMENTS}; PDF, DOCX, XLSX, TXT, MD, CSV)",
        accept_multiple_files=True,
        type=["pdf", "docx", "xlsx", "xls", "txt", "md", "csv"],
    )
    if uploaded_files and len(uploaded_files) > MAX_DOCUMENTS:
        st.warning(
            f"{len(uploaded_files)} files selected, only the first {MAX_DOCUMENTS} will be used: "
            + ", ".join(f.name for f in uploaded_files[MAX_DOCUMENTS:])
        )

    st.markdown("### Step 3. RCA level")
    st.caption("Determined automatically from the issue and documents when you generate the report.")

    manual_level = None
    with st.expander("Advanced: set the level manually instead"):
        override_on = st.checkbox("Override automatic level selection")
        manual_level = st.radio(
            "Select depth",
            options=[1, 2, 3],
            index=1,
            format_func=lambda lv: f"{LEVEL_INFO[lv]['name']}",
            horizontal=True,
            disabled=not override_on,
        )
        if override_on:
            info = LEVEL_INFO[manual_level]
            st.caption(
                f"Focus: {info['focus']} | Correction: {info['correction']} | "
                f"Corrective action: {info['corrective_action']} | "
                f"Verification included: {'yes' if info['include_verification'] else 'no'}"
            )
        else:
            manual_level = None

    generate = st.button("Step 3-5. Generate RCA report", type="primary", disabled=not issue.strip())

    if generate:
        tmp_path = _write_uploaded_docs(uploaded_files)

        with st.status("Generating RCA report...", expanded=True) as status:
            st.write("Extracting supporting documents...")
            gathered = gather_documents(tmp_path, query=issue)
            documents = [(name, text) for name, text, _, _ in gathered]
            for name, text, measurements, ledger in gathered:
                mode = "section-aware evidence brief, compressed" if "evidence brief" in text else "sent in full, no compression needed"
                st.write(f"- {name}: {len(text)} chars extracted ({mode})")
                if measurements:
                    st.write(f"  &nbsp;&nbsp;{len(measurements)} numeric evidence item(s) extracted (protected, always preserved)")
                if ledger:
                    st.write(f"  &nbsp;&nbsp;{len(ledger)} evidence ledger item(s) extracted (sections not in the brief, one sentence each)")

            measurements_block = render_measurements_table([(name, m) for name, _, m, _ in gathered])
            if measurements_block:
                total = sum(len(m) for _, _, m, _ in gathered)
                st.write(f"Numeric evidence table: {total} item(s) across {len(gathered)} document(s) - carried through synthesis untouched.")

            ledger_block = render_evidence_ledger([(name, l) for name, _, _, l in gathered])
            if ledger_block:
                total_ledger = sum(len(l) for _, _, _, l in gathered)
                st.write(f"Evidence ledger: {total_ledger} item(s) across {len(gathered)} document(s) - carried through synthesis untouched.")

            if manual_level is not None:
                level = manual_level
                st.write(f"Using manually selected {LEVEL_INFO[level]['name']}.")
            else:
                st.write("Determining RCA level...")
                try:
                    triage = recommend_level(issue, documents, on_note=st.write)
                except Exception as exc:  # noqa: BLE001
                    st.write(f"Triage failed ({exc}), defaulting to Level 2.")
                    level = 2
                else:
                    level = triage["recommended_level"]
                    st.write(f"{LEVEL_INFO[level]['name']}: {triage['reasoning']}")

            st.write(f"Synthesizing report via NMDC, {LEVEL_INFO[level]['name']} (LLM-only, no knowledge base)...")
            try:
                data = synthesize_rca(
                    issue, documents, level=level, measurements_block=measurements_block,
                    ledger_block=ledger_block, on_note=st.write,
                )
            except Exception as exc:  # noqa: BLE001
                status.update(label="Generation failed", state="error")
                st.error(str(exc))
                return

            st.write("Extracting images from supporting documents...")
            images = gather_images(tmp_path)
            if images:
                st.write(f"{len(images)} image(s) found: " + ", ".join(
                    f"{img.source_doc} p{img.page_number}" for img in images
                ))
            else:
                st.write("No qualifying images found.")

            output_path = tmp_path / "RCA_Report.docx"
            evidence_files = [name for name, _ in documents]
            fill_template(str(DEFAULT_TEMPLATE), str(output_path), data, evidence_files, images=images)
            report_bytes = output_path.read_bytes()

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            saved_name = f"{_slugify(data.get('title'))}_{timestamp}.docx"
            saved_path = OUTPUT_DIR / saved_name
            saved_path.write_bytes(report_bytes)
            st.write(f"Saved to {saved_path}")

            status.update(label="Report generated", state="complete")

        st.session_state["report_data"] = data
        st.session_state["report_bytes"] = report_bytes
        st.session_state["report_images"] = images
        st.session_state["report_measurements"] = [(name, m) for name, _, m, _ in gathered if m]
        st.session_state["report_ledger"] = [(name, l) for name, _, _, l in gathered if l]
        st.session_state["report_saved_path"] = str(saved_path)

    if "report_data" in st.session_state:
        st.markdown("### Step 6-7. Review and download")
        saved_path = st.session_state.get("report_saved_path")
        if saved_path:
            st.success(f"Saved to: {saved_path}")
        st.download_button(
            "Download RCA report (.docx)",
            data=st.session_state["report_bytes"],
            file_name=pathlib.Path(saved_path).name if saved_path else "RCA_Report.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        st.caption("Every generated report is also saved automatically in the output/ folder shown above - the downloaded file is an editable Word document.")
        with st.expander("Preview report content", expanded=True):
            render_report_preview(st.session_state["report_data"])
            images = st.session_state.get("report_images") or []
            if images:
                st.markdown("**Images included in Supporting Evidence**")
                cols = st.columns(min(len(images), 4))
                for i, img in enumerate(images):
                    with cols[i % len(cols)]:
                        st.image(img.data, caption=f"{img.source_doc} p{img.page_number}")

        doc_measurements = st.session_state.get("report_measurements") or []
        if doc_measurements:
            with st.expander(f"Protected numeric evidence ({sum(len(m) for _, m in doc_measurements)} items)"):
                st.caption("Extracted independently of the narrative text above - only populated when a document was large enough to need compression.")
                for name, measurements in doc_measurements:
                    st.markdown(f"**{name}**")
                    st.table([
                        {"Parameter": m["parameter"], "Value": m["value"], "Unit": m["unit"], "Location": m["source_location"] or "-"}
                        for m in measurements
                    ])

        doc_ledger = st.session_state.get("report_ledger") or []
        if doc_ledger:
            with st.expander(f"Evidence ledger ({sum(len(l) for _, l in doc_ledger)} sections not in the brief)"):
                st.caption("One representative sentence per section that didn't fit the evidence brief's budget - a pointer to what else exists, not a substitute for it.")
                for name, ledger in doc_ledger:
                    st.markdown(f"**{name}**")
                    st.table([
                        {"Section": item["section"], "Representative sentence": item["finding"]}
                        for item in ledger
                    ])


if __name__ == "__main__":
    main()

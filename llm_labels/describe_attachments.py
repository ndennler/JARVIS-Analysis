"""
Describes every file a student uploaded as a message attachment
(data/file-export/file-export/<file_id>__<original_filename>.<ext>) using
the local Qwen3.5 model (see llm_labels/llm_serving/serve_qwen.py) and
writes one row per file to
llm_labels/data/metadata/attachment_descriptions.csv — file_id ->
description, so any script that already has a file_id (e.g. a "File IDs"
column from the chat export) can look up what that attachment actually was.

Handling by file type:
  - Images (png/jpg/jpeg/gif/webp/bmp): sent to the model as a vision input
    (base64 data URL) — this model IS multimodal, verified directly against
    the running server before writing this script.
  - PDF: text extracted via PyMuPDF (fitz). If a page has next to no
    extractable text (a scanned/image-only PDF), its first page is
    rendered to an image instead and described via vision, same as a
    regular image.
  - DOCX: text extracted via python-docx.
  - XLSX: sheet names + shape + a small preview of each sheet, via pandas.
  - txt/py/json/csv/m and anything else unrecognized: read as plain text.
  - .DS_Store and other zero-byte/junk files: skipped.
Text pulled from any of the above is truncated to MAX_TEXT_CHARS before
being sent to the model, to keep prompts bounded — see _truncate().

Thinking is OFF by default for this script (--enable-thinking to turn it
back on) — verified directly against the running server that a single
image description call takes ~60-70s either way under current server load
(there's a large concurrent 06_discover_features.py job sharing the same
vLLM server as of this writing), and thinking didn't measurably improve
description quality for this fairly simple perception task, so it's not
worth the extra latency by default here.

Incremental and resumable like every other llm_labels script: writes to the
output CSV as results come in (append mode), and skips any file_id already
present in it on a rerun — safe to Ctrl+C and restart.

Usage:
    python3 describe_attachments.py
    python3 describe_attachments.py --limit 10          # smoke-test a few files first
    python3 describe_attachments.py --concurrency 8      # gentler on a shared server
    python3 describe_attachments.py --enable-thinking
"""

import argparse
import base64
import csv
import io
import mimetypes
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitz  # PyMuPDF
import openai
import pandas as pd
from docx import Document

ROOT = Path(__file__).parent.parent
ATTACHMENTS_DIR = ROOT / "data" / "file-export" / "file-export"
OUTPUT_CSV = Path(__file__).parent / "data" / "metadata" / "attachment_descriptions.csv"

DEFAULT_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4-thinking"
BASE_URL = "http://localhost:8000/v1"

MAX_TEXT_CHARS = 6000  # ~1500 tokens — enough for a description, not the whole document
MIN_PDF_TEXT_CHARS = 40  # below this, treat the page as scanned/image-only and use vision instead

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
SKIP_FILENAMES = {".DS_Store"}

CSV_FIELDS = ["file_id", "filename_on_disk", "original_filename", "extension", "method", "description"]

PROMPT_TEMPLATE = """\
You are looking at a file a student uploaded while working on the JARVIS \
Challenge, an engineering design competition (designing/building a small \
turbojet engine). In 1-2 sentences, briefly describe what this {kind} shows \
or contains — focus on its actual content/purpose (e.g. "a CAD cross-section \
of a bearing housing", "a spreadsheet of thrust test results", "an error \
message from a CFD solver"), not generic file metadata.

Respond with ONLY the description — no preamble, no quotes, no markdown.

{content_block}\
"""

_client = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(base_url=BASE_URL, api_key="not-needed")
    return _client


def _truncate(text: str) -> tuple[str, bool]:
    text = text.strip()
    if len(text) <= MAX_TEXT_CHARS:
        return text, False
    return text[:MAX_TEXT_CHARS], True


def _parse_filename(path: Path) -> tuple[str, str]:
    """<file_id>__<original_filename> -> (file_id, original_filename)."""
    file_id, _, original = path.name.partition("__")
    return file_id, original or path.name


def _image_data_url(image_bytes: bytes, ext: str) -> str:
    mime = mimetypes.types_map.get(ext, "image/png")
    b64 = base64.b64encode(image_bytes).decode()
    return f"data:{mime};base64,{b64}"


def _extract_pdf_text_or_image(path: Path) -> tuple[str, bytes | None]:
    """Returns (text, None) if the PDF has real extractable text, or
    ("", first_page_png_bytes) if it looks scanned/image-only."""
    doc = fitz.open(path)
    try:
        text = "\n".join(page.get_text() for page in doc)
        if len(text.strip()) >= MIN_PDF_TEXT_CHARS:
            return text, None
        # Scanned/image-only PDF — render page 1 at a modest resolution.
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
        return "", pix.tobytes("png")
    finally:
        doc.close()


def _extract_docx_text(path: Path) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _extract_xlsx_summary(path: Path) -> str:
    sheets = pd.read_excel(path, sheet_name=None, nrows=5)
    parts = []
    for name, df in sheets.items():
        parts.append(f"Sheet '{name}' ({df.shape[1]} columns): {list(df.columns)}\n{df.head(5).to_string()}")
    return "\n\n".join(parts)


def build_request(path: Path) -> dict | None:
    """Returns kwargs for a chat.completions.create() call describing this
    file, or None if the file should be skipped entirely."""
    if path.name in SKIP_FILENAMES or path.stat().st_size == 0:
        return None

    ext = path.suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        content = [
            {"type": "text", "text": PROMPT_TEMPLATE.format(kind="image", content_block="")},
            {"type": "image_url", "image_url": {"url": _image_data_url(path.read_bytes(), ext)}},
        ]
        return {"messages": [{"role": "user", "content": content}], "method": "vision"}

    if ext == ".pdf":
        try:
            text, image_bytes = _extract_pdf_text_or_image(path)
        except Exception as e:
            return {"error": f"PDF read failed: {e!r}"}
        if image_bytes is not None:
            content = [
                {"type": "text", "text": PROMPT_TEMPLATE.format(kind="scanned PDF page", content_block="")},
                {"type": "image_url", "image_url": {"url": _image_data_url(image_bytes, ".png")}},
            ]
            return {"messages": [{"role": "user", "content": content}], "method": "vision (scanned pdf)"}
        text, truncated = _truncate(text)
        note = " (truncated)" if truncated else ""
        prompt = PROMPT_TEMPLATE.format(kind="PDF document", content_block=f"PDF text{note}:\n{text}")
        return {"messages": [{"role": "user", "content": prompt}], "method": "pdf_text"}

    if ext == ".docx":
        try:
            text = _extract_docx_text(path)
        except Exception as e:
            return {"error": f"DOCX read failed: {e!r}"}
        text, truncated = _truncate(text)
        note = " (truncated)" if truncated else ""
        prompt = PROMPT_TEMPLATE.format(kind="Word document", content_block=f"Document text{note}:\n{text}")
        return {"messages": [{"role": "user", "content": prompt}], "method": "docx_text"}

    if ext == ".xlsx":
        try:
            text = _extract_xlsx_summary(path)
        except Exception as e:
            return {"error": f"XLSX read failed: {e!r}"}
        text, truncated = _truncate(text)
        note = " (truncated)" if truncated else ""
        prompt = PROMPT_TEMPLATE.format(kind="spreadsheet", content_block=f"Spreadsheet preview{note}:\n{text}")
        return {"messages": [{"role": "user", "content": prompt}], "method": "xlsx_text"}

    # Fallback: try reading as plain text (.txt, .py, .json, .csv, .m, etc.)
    try:
        text = path.read_text(errors="replace")
    except Exception as e:
        return {"error": f"Read failed: {e!r}"}
    text, truncated = _truncate(text)
    note = " (truncated)" if truncated else ""
    prompt = PROMPT_TEMPLATE.format(kind=f"{ext.lstrip('.')} file", content_block=f"File contents{note}:\n{text}")
    return {"messages": [{"role": "user", "content": prompt}], "method": "plain_text"}


def describe_file(model: str, path: Path, enable_thinking: bool, max_tokens: int) -> dict:
    file_id, original_name = _parse_filename(path)
    row = {
        "file_id": file_id, "filename_on_disk": path.name, "original_filename": original_name,
        "extension": path.suffix.lower(),
    }

    request = build_request(path)
    if request is None:
        return {**row, "method": "skipped", "description": ""}
    if "error" in request:
        return {**row, "method": "error", "description": request["error"]}

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=model,
            messages=request["messages"],
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        )
        description = (response.choices[0].message.content or "").strip()
        if not description:
            return {**row, "method": request["method"], "description": "[empty response — possibly ran out of tokens]"}
        return {**row, "method": request["method"], "description": description}
    except Exception as e:
        return {**row, "method": "error", "description": f"API call failed: {e!r}"}


def load_done_ids() -> set[str]:
    if not OUTPUT_CSV.exists():
        return set()
    return set(pd.read_csv(OUTPUT_CSV)["file_id"].astype(str))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=16, help="Requests in flight at once (default 16 — kept "
                         "modest since a shared vLLM server may have other work running against it).")
    parser.add_argument("--limit", type=int, default=None, help="Only process this many files (smoke-testing).")
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--enable-thinking", action="store_true", help="Off by default for this script — see module docstring.")
    args = parser.parse_args()

    all_files = sorted(p for p in ATTACHMENTS_DIR.iterdir() if p.is_file())
    done_ids = load_done_ids()
    pending = [p for p in all_files if _parse_filename(p)[0] not in done_ids]
    print(f"{len(all_files)} file(s) total, {len(done_ids)} already described, {len(pending)} pending")

    if args.limit:
        pending = pending[:args.limit]
        print(f"--limit set: processing only {len(pending)} file(s)")

    if not pending:
        print("Nothing to do.")
        return

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not OUTPUT_CSV.exists()
    n_done = 0
    n_error = 0

    with open(OUTPUT_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(describe_file, args.model, path, args.enable_thinking, args.max_tokens): path
                for path in pending
            }
            for future in as_completed(futures):
                path = futures[future]
                row = future.result()
                writer.writerow(row)
                f.flush()
                n_done += 1
                if row["method"] == "error":
                    n_error += 1
                    print(f"  [{n_done}/{len(pending)}] ERROR {path.name}: {row['description']}", flush=True)
                else:
                    print(f"  [{n_done}/{len(pending)}] ({row['method']}) {path.name}: {row['description'][:100]}", flush=True)

    print(f"\nDone. {n_done} file(s) processed, {n_error} error(s). Output: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()

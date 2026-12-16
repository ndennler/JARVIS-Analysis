"""
Local web interface for hand-labeling the sampled conversations (see
sample_conversations.py) for the 17 engineering behaviors in behaviors.json,
one behavior at a time. Standard library only — run it and open the printed
URL in a browser:

    python3 labeling_app.py            # http://localhost:8765
    python3 labeling_app.py --port 9000
    python3 labeling_app.py --show-model-labels   # also show each LLM's label
                                                  # for the current behavior

--show-model-labels reads the most recent jarvis_score_labels_<model>_<date>.csv
per model from generated_metrics/jarvis_metric/ and shows, in the sidebar, which
models marked the behavior present and in which messages. It also shows every
other annotator's label (from labels/<name>_state.json, re-read on each page
load) and the messages they highlighted; your own labels aren't repeated there.
It's off by default so neither biases fresh hand labels.

Every label change is saved immediately to:
  - labels/<annotator>_state.json   the source of truth (labels + highlighted
                                    evidence). The CSVs below are regenerated
                                    from it on every save.
  - output/human_labels_engineering_<annotator>_<date>.csv
        conversation_id + one True/False column per behavior — the same shape
        as generated_metrics/human_labels/human_labels_NAME_DATE.csv, but
        with the engineering behaviors as columns. A behavior not yet labeled
        for a conversation is left blank rather than written as False.
  - output/human_labels_engineering_<annotator>_<date>_evidence.csv
        one row per highlighted passage: conversation_id, behavior,
        message_number, char_start, char_end, selected_text. char_start/
        char_end are offsets into that message's "Message" text in
        conversations/<conversation_id>.csv.

<date> is the date of the save, so the CSVs track the most recent session; the
previous-dated CSVs for the same annotator are removed when a newer date is
written (they're derived from the state file, which is never deleted).
"""

import argparse
import csv
import json
import re
import threading
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).parent
CONVERSATIONS_DIR = HERE / "conversations"
MANIFEST_CSV = HERE / "sampled_conversations.csv"
BEHAVIORS_JSON = HERE / "behaviors.json"
INDEX_HTML = HERE / "index.html"
LABELS_DIR = HERE / "labels"
OUTPUT_DIR = HERE / "output"
MODEL_LABELS_DIR = HERE.parent / "generated_metrics" / "jarvis_metric"
MODEL_LABELS_RE = re.compile(r"^jarvis_score_labels_(.+)_(\d{4}-\d{2}-\d{2})\.csv$")

ANNOTATOR_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
SAVE_LOCK = threading.Lock()


# ── Data ─────────────────────────────────────────────────────────────────────

def load_behaviors() -> list[dict]:
    return json.loads(BEHAVIORS_JSON.read_text())


def load_manifest() -> list[dict]:
    with open(MANIFEST_CSV, newline="") as f:
        return list(csv.DictReader(f))


def load_conversation(conv_id: str) -> list[dict]:
    with open(CONVERSATIONS_DIR / f"{conv_id}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["Message #"]))
    return [
        {
            "number": int(r["Message #"]),
            "is_user": r["Model/Sender"].upper() == "USER",
            "sender": r["Model/Sender"],
            "text": r["Message"],
            "created_at": r["Created At"],
            "attachments": r.get("File Descriptions") or "",
        }
        for r in rows
    ]


def load_model_labels(conv_ids: list[str], behaviors: list[str]) -> dict:
    """{model: {conversation_id: {behavior: [message numbers]}}} from the most
    recent CSV per model. A behavior is listed only when the model marked it
    present; an empty list means present without message numbers."""
    latest: dict[str, tuple[str, Path]] = {}
    for path in sorted(MODEL_LABELS_DIR.glob("jarvis_score_labels_*.csv")):
        m = MODEL_LABELS_RE.match(path.name)
        if m and (m.group(1) not in latest or m.group(2) > latest[m.group(1)][0]):
            latest[m.group(1)] = (m.group(2), path)
    wanted = set(conv_ids)
    out = {}
    for model, (_, path) in sorted(latest.items()):
        per_conv = {}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["conversation_id"] not in wanted:
                    continue
                per_conv[row["conversation_id"]] = {
                    b: [int(n) for n in (row.get(f"{b}_message_nums") or "").split(";") if n.strip()]
                    for b in behaviors if row.get(b) == "True"
                }
        out[model] = per_conv
    return out


def load_human_labels() -> dict:
    """{annotator: {conversation_id: {behavior: {"present": bool, "messages":
    [highlighted message numbers]}}}} from every labels/*_state.json. Only
    labeled cells are included, so a missing behavior means not labeled yet."""
    out = {}
    for name in list_annotators():
        per_conv: dict = {}
        for behavior, convs in load_state(name).get("labels", {}).items():
            for conv_id, label in convs.items():
                if label is None:
                    continue
                nums = sorted({e["message_number"] for e in label.get("evidence", [])})
                per_conv.setdefault(conv_id, {})[behavior] = {"present": bool(label["present"]), "messages": nums}
        out[name] = per_conv
    return out


def load_all_data(show_model_labels: bool = False) -> dict:
    manifest = load_manifest()
    conversations = []
    for row in manifest:
        conversations.append({
            "id": row["conversation_id"],
            "order": int(row["order"]),
            "week": int(row["week"]),
            "user_id": row["user_id"],
            "team_id": row["team_id"],
            "start": row["conversation_start"],
            "messages": load_conversation(row["conversation_id"]),
        })
    behaviors = load_behaviors()
    data = {"behaviors": behaviors, "conversations": conversations}
    if show_model_labels:
        data["model_labels"] = load_model_labels([c["id"] for c in conversations], [b["key"] for b in behaviors])
    return data


# ── Label storage ────────────────────────────────────────────────────────────

def state_path(annotator: str) -> Path:
    return LABELS_DIR / f"{annotator}_state.json"


def load_state(annotator: str) -> dict:
    path = state_path(annotator)
    if path.exists():
        return json.loads(path.read_text())
    return {"annotator": annotator, "labels": {}}


def list_annotators() -> list[str]:
    return sorted(p.name[: -len("_state.json")] for p in LABELS_DIR.glob("*_state.json"))


def save_state(annotator: str, labels: dict) -> dict:
    """labels: {behavior: {conversation_id: {"present": bool, "evidence": [...]}}}"""
    with SAVE_LOCK:
        LABELS_DIR.mkdir(exist_ok=True)
        state = {"annotator": annotator, "updated_at": datetime.now().isoformat(timespec="seconds"), "labels": labels}
        tmp = state_path(annotator).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(state_path(annotator))
        write_csvs(annotator, labels)
    return state


def write_csvs(annotator: str, labels: dict):
    OUTPUT_DIR.mkdir(exist_ok=True)
    behaviors = [b["key"] for b in load_behaviors()]
    conv_ids = [row["conversation_id"] for row in load_manifest()]
    stem = f"human_labels_engineering_{annotator}_{date.today().isoformat()}"

    with open(OUTPUT_DIR / f"{stem}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["conversation_id", *behaviors])
        for conv_id in conv_ids:
            row = [conv_id]
            for b in behaviors:
                label = labels.get(b, {}).get(conv_id)
                row.append("" if label is None else str(bool(label["present"])))
            writer.writerow(row)

    with open(OUTPUT_DIR / f"{stem}_evidence.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["conversation_id", "behavior", "message_number", "char_start", "char_end", "selected_text"])
        for conv_id in conv_ids:
            for b in behaviors:
                label = labels.get(b, {}).get(conv_id)
                if not label:
                    continue
                for ev in sorted(label.get("evidence", []), key=lambda e: (e["message_number"], e["start"])):
                    writer.writerow([conv_id, b, ev["message_number"], ev["start"], ev["end"], ev["text"]])

    # Older-dated exports for this annotator are superseded by the one just written.
    current = {f"{stem}.csv", f"{stem}_evidence.csv"}
    pattern = re.compile(rf"^human_labels_engineering_{re.escape(annotator)}_\d{{4}}-\d{{2}}-\d{{2}}(_evidence)?\.csv$")
    for old in OUTPUT_DIR.iterdir():
        if pattern.match(old.name) and old.name not in current:
            old.unlink()


# ── HTTP ─────────────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    data_cache: dict | None = None
    show_model_labels = False

    def log_message(self, fmt, *args):  # keep the terminal quiet except for errors
        pass

    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200):
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _annotator(self, value: str | None) -> str | None:
        return value if value and ANNOTATOR_RE.match(value) else None

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/data":
            if Handler.data_cache is None:
                Handler.data_cache = load_all_data(Handler.show_model_labels)
            data = Handler.data_cache
            if Handler.show_model_labels:
                # Not cached: other annotators may still be labeling.
                data = {**data, "human_labels": load_human_labels()}
            self._json(data)
        elif url.path == "/api/annotators":
            self._json(list_annotators())
        elif url.path == "/api/state":
            annotator = self._annotator(parse_qs(url.query).get("annotator", [None])[0])
            if not annotator:
                return self._json({"error": "invalid annotator name"}, 400)
            self._json(load_state(annotator))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/state":
            return self._json({"error": "not found"}, 404)
        payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        annotator = self._annotator(payload.get("annotator"))
        if not annotator:
            return self._json({"error": "invalid annotator name"}, 400)
        state = save_state(annotator, payload.get("labels", {}))
        self._json({"ok": True, "updated_at": state["updated_at"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--show-model-labels", action="store_true",
                        help="show each LLM's and each other annotator's label for the current behavior (off by default)")
    args = parser.parse_args()
    Handler.show_model_labels = args.show_model_labels

    if not MANIFEST_CSV.exists():
        raise SystemExit("No sampled_conversations.csv — run sample_conversations.py first.")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Labeling interface running at http://localhost:{args.port}  (Ctrl+C to stop)")
    print(f"Labels save to {LABELS_DIR}/ and CSVs to {OUTPUT_DIR}/")
    if args.show_model_labels:
        print(f"Showing LLM labels from {MODEL_LABELS_DIR}/ and other annotators' labels from {LABELS_DIR}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Lightweight local HTTP server for the SketchBelief blinded 2AFC study with live disk auto-save."""

from __future__ import annotations

import argparse
import functools
import json
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class HumanEvalHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory: str, responses_dir: Path, **kwargs):
        self.responses_dir = responses_dir
        super().__init__(*args, directory=directory, **kwargs)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/api/status":
            saved = sorted(p.name for p in self.responses_dir.glob("*_2afc_responses.json"))
            body = json.dumps({"status": "ok", "saved_files": saved}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/api/submit":
            self.send_error(404, "Unknown endpoint")
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        rater_raw = str(payload.get("rater_id", "rater")).strip().lower()
        safe_rater = re.sub(r"[^a-z0-9_-]", "_", rater_raw) or "rater"
        self.responses_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.responses_dir / f"{safe_rater}_2afc_responses.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        resp = json.dumps({"status": "saved", "saved_path": str(out_path)}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve the blinded 2AFC rater packet with automatic JSON saving.")
    parser.add_argument("--root", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/human_eval_2afc"))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    packet_dir = args.root / "rater_packet"
    resp_dir = args.root / "responses"
    if not (packet_dir / "index.html").exists():
        raise FileNotFoundError(f"Packet not found at {packet_dir}. Run scripts/build_human_eval_2afc.py first.")

    handler_cls = functools.partial(HumanEvalHandler, directory=str(packet_dir), responses_dir=resp_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"Serving blinded 2AFC UI at http://{args.host}:{args.port}", flush=True)
    print(f"SSH tunnel tip: ssh -L {args.port}:127.0.0.1:{args.port} <cluster-host>", flush=True)
    print(f"Responses save automatically to: {resp_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

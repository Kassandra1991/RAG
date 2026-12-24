import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation import answer_question, generation_model
from src.retrieval import ACCESS_LEVELS

HOST_V4 = "127.0.0.1"
HOST_V6 = "::1"
PORT = 8765
PAGE_PATH = Path(__file__).with_name("chat.html")


class ChatHTTPServerV6(ThreadingHTTPServer):
    address_family = socket.AF_INET6


class ChatHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    def _send(self, status, body, content_type):
        payload = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status, payload):
        self._send(status, json.dumps(payload), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, PAGE_PATH.read_text(encoding="utf-8"), "text/html; charset=utf-8")
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/ask":
            self._send_json(404, {"error": "Not found"})
            return

        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Request body must be JSON"})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "Request body must be a JSON object"})
            return

        access = str(payload.get("access") or "public").strip() or "public"
        if access not in ACCESS_LEVELS:
            self._send_json(400, {"error": "access must be public or internal"})
            return

        question = str(payload.get("question") or "").strip()
        if not question:
            self._send_json(400, {"error": "Question text is required"})
            return

        try:
            result = answer_question(question, access)
        except Exception as exc:
            detail = str(exc).splitlines()[0].strip()
            if len(detail) > 240:
                detail = detail[:240]
            self._send_json(500, {"error": "Answer generation failed: " + detail})
            return

        self._send_json(
            200,
            {
                "answer": result["answer"],
                "cited_chunk_ids": result["cited_chunk_ids"],
                "supported": result["supported"],
            },
        )


def main():
    generation_model()
    server_v4 = ThreadingHTTPServer((HOST_V4, PORT), ChatHandler)
    server_v6 = ChatHTTPServerV6((HOST_V6, PORT), ChatHandler)
    thread_v6 = threading.Thread(target=server_v6.serve_forever, daemon=True)
    thread_v6.start()
    print(f"Serving chat on http://localhost:{PORT}", flush=True)
    print(f"Serving chat on http://{HOST_V4}:{PORT}", flush=True)
    print(f"Serving chat on http://[{HOST_V6}]:{PORT}", flush=True)
    try:
        server_v4.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server_v4.shutdown()
        server_v6.shutdown()
        server_v4.server_close()
        server_v6.server_close()


if __name__ == "__main__":
    main()

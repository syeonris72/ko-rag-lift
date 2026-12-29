"""시험용 가짜 vLLM 서버 (localhost, 표준 라이브러리만). GPU 없이 HTTP 경로 · 인증 · 스트리밍 · 처리량 측정을 점검.

- prefill_tps · decode_tps: 서버 전체의 입력 · 출력 처리량. 가상 시계로 요청들이 나눠 씀
- 실제 vLLM 의 배치 동작을 흉내 내는 것은 아님
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable


class _Pipe:
    """초당 rate 토큰을 처리하는 자원. 예약한 양이 끝나는 시각까지 기다림."""

    def __init__(self, rate: float):
        self.rate, self.free, self.lock = rate, 0.0, threading.Lock()

    def use(self, n: float) -> None:
        with self.lock:
            self.free = max(time.perf_counter(), self.free) + n / self.rate
            until = self.free
        time.sleep(max(0.0, until - time.perf_counter()))


class FakeVLLM:
    def __init__(self, model: str, responder: Callable[[dict], str], *, api_key: str | None = "test-key",
                 max_model_len: int = 16384, prefill_tps: float = 1e6, decode_tps: float = 1e6):
        self.model, self.responder, self.api_key, self.max_model_len = model, responder, api_key, max_model_len
        self.prefill, self.decode = _Pipe(prefill_tps), _Pipe(decode_tps)
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, code: int, obj: dict) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _denied(self) -> bool:
                if outer.api_key and self.headers.get("Authorization") != f"Bearer {outer.api_key}":
                    self._json(401, {"error": "Unauthorized"})
                    return True
                return False

            def do_GET(self):
                if self.path == "/version":
                    return self._json(200, {"version": "fake"})
                if not self._denied():
                    self._json(200, {"object": "list", "data": [
                        {"id": outer.model, "object": "model", "max_model_len": outer.max_model_len}]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self._denied():
                    return
                if req["model"] != outer.model:
                    return self._json(404, {"error": {"message": "model not found"}})
                outer.requests.append(req)
                pt = sum(len(str(m["content"])) for m in req["messages"]) // 2
                text = outer.responder(req)
                ct = req["max_tokens"] if req.get("ignore_eos") else min(req["max_tokens"], max(1, len(text) // 2))
                usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
                outer.prefill.use(pt)
                base = {"id": "x", "created": 0, "model": outer.model}
                if not req.get("stream"):
                    outer.decode.use(ct)
                    return self._json(200, {**base, "object": "chat.completion", "usage": usage, "choices": [
                        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send(obj) -> None:
                    raw = f"data: {obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)}\n\n".encode()
                    self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
                    self.wfile.flush()

                chunk = {**base, "object": "chat.completion.chunk"}
                left = ct
                while left > 0:
                    k = min(16, left)
                    if left != ct:          # 첫 묶음은 프리필이 끝나자마자 보냄
                        outer.decode.use(k)
                    left -= k
                    send({**chunk, "choices": [{"index": 0, "delta": {"content": "가"}, "finish_reason": None}]})
                send({**chunk, "choices": [], "usage": usage})
                send("[DONE]")
                self.wfile.write(b"0\r\n\r\n")

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 128

        self.server = Server(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self) -> "FakeVLLM":
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()

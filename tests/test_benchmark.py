import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from flashspec_qwen_38fn.benchmark import sample, run


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        broken = False

        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            if self.path == '/v1/models':
                self.wfile.write(b'{"data": [{"id": "public-model"}]}')

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert request['stream'] and request['stream_options']['include_usage']
            assert request['temperature'] == 1.0 and request['top_k'] == 20
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n')
            if not self.broken:
                self.wfile.write(b'data: {"choices":[],"usage":{"completion_tokens":2}}\n\ndata: [DONE]\n\n')

    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{http.server_port}', Handler
    finally:
        http.shutdown()
        http.server_close()
        thread.join()


def test_streamed_usage_and_health(server):
    url, _ = server
    result = run(url, 2, 0.03)
    assert result['completed'] >= 2
    assert result['completion_tokens'] == result['completed'] * 2
    assert result['elapsed_including_drain_s'] >= 0.03
    assert result['output_tokens_per_s'] > 0


def test_incomplete_stream_is_failure(server):
    url, handler = server
    handler.broken = True
    with pytest.raises(RuntimeError, match='Incomplete SSE'):
        sample(url, 'public-model', 5)

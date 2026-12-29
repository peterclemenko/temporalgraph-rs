#!/usr/bin/env bash
# End-to-end Streamable HTTP (/mcp/) smoke test matching `docs/mcp.md`.
set -euo pipefail

TMP_DIR="$(mktemp -d /tmp/temporalgraph-mcp-http-XXXXXX)"
LLM_PID=""
SRV_PID=""

cleanup() {
    [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null || true
    [ -n "$LLM_PID" ] && kill "$LLM_PID" 2>/dev/null || true
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

cargo build -p temporalgraph-server --no-default-features --features grafeo,mcp-http >/dev/null

read -r LLM_PORT HTTP_PORT < <(python3 -c '
import socket
def fp():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p
print(fp(), fp())
')

python3 - "$LLM_PORT" <<'PY' &
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n).decode())
        if self.path == "/v1/chat/completions":
            msgs = json.dumps(body.get("messages", []))
            if "contradict" in msgs.lower():
                content = json.dumps({"contradicted_edge_uuids": [], "reason": None})
            else:
                content = json.dumps({
                    "entities": [
                        {"name": "Alice", "labels": ["Person"], "summary": "Engineer", "attributes": {}},
                        {"name": "Acme", "labels": ["Organization"], "summary": "Company", "attributes": {}}
                    ],
                    "edges": [{
                        "source_name": "Alice", "target_name": "Acme",
                        "relation_name": "WORKS_AT", "fact": "Alice works at Acme.",
                        "valid_at": None, "invalid_at": None, "attributes": {}
                    }]
                })
            resp = {"id": "mock", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}
        elif self.path == "/v1/embeddings":
            resp = {"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.5, 1.0]}], "usage": {"prompt_tokens": 5, "total_tokens": 5}}
        else:
            self.send_response(404); self.end_headers(); return
        raw = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
PY
LLM_PID=$!

cat >"$TMP_DIR/config.ron" <<RON
(
    llm: (
        base_url: "http://127.0.0.1:${LLM_PORT}/v1",
        api_key: Some("k"), api_key_env: None,
        chat_model: "mock", embedding_model: Some("mock-embed"),
        temperature: Some(0.0), timeout_ms: 5000, max_retries: 1,
        initial_backoff_ms: 50, max_backoff_ms: 200,
        use_json_schema_response_format: true,
    ),
    server: (bind_addr: "127.0.0.1:${HTTP_PORT}", mcp_http_path: "/mcp", request_timeout_secs: 10),
    backend: (
        kind: Grafeo,
        neo4j_uri: "127.0.0.1:7687", neo4j_user: "neo4j", neo4j_password_env: "NEO4J_PASSWORD",
        falkordb_url: "redis://127.0.0.1:6379", falkordb_graph: "temporalgraph",
        dgraph_endpoint: "http://127.0.0.1:9080",
        grafeo_data_dir: Some("${TMP_DIR}/grafeo"),
    ),
    telemetry: (service_name: "temporalgraph-server", enable_otlp: false, otlp_endpoint: None),
    events: (
        topic_prefix: "temporalgraph", max_in_flight: 16,
        nats_url: None, nats_ingest_subject: "temporalgraph.episodes.*",
        mqtt_host: None, mqtt_port: None, mqtt_ingest_topic: "temporalgraph/episodes/+",
        kafka_brokers: None, kafka_group_id: "temporalgraph-events", kafka_ingest_topics: ["temporalgraph.episodes"],
    ),
)
RON

target/debug/temporalgraph-server --config "$TMP_DIR/config.ron" --backend grafeo serve --bind "127.0.0.1:${HTTP_PORT}" --mcp-http-path /mcp >"$TMP_DIR/server.log" 2>&1 &
SRV_PID=$!

for _ in $(seq 1 50); do
    (echo >/dev/tcp/127.0.0.1/"$HTTP_PORT") >/dev/null 2>&1 && break
    sleep 0.1
done

python3 - "http://127.0.0.1:${HTTP_PORT}/mcp/" <<'PY'
import json, sys, urllib.request

url = sys.argv[1]

def post_mcp(payload, session_id=None):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json, text/event-stream")
    if session_id:
        req.add_header("Mcp-Session-Id", session_id)
    with urllib.request.urlopen(req, timeout=5) as resp:
        sid = resp.headers.get("Mcp-Session-Id") or session_id
        raw = resp.read().decode()
        if not raw.strip():
            return resp.status, sid, None
        # Parse either JSON or SSE data: line
        for line in raw.splitlines():
            if line.startswith("data:") and line[5:].strip():
                return resp.status, sid, json.loads(line[5:].strip())
        return resp.status, sid, json.loads(raw)

st, sid, init = post_mcp({
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "http-smoke", "version": "0.1.0"}}
})
assert st == 200 and sid and init["id"] == 1, (st, sid, init)

st_n, _, _ = post_mcp({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, sid)
assert st_n in (200, 202), st_n

st_l, _, tools = post_mcp({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, sid)
assert st_l == 200 and any(t["name"] == "memory_add_episode" for t in tools["result"]["tools"])

st_c, _, call = post_mcp({
    "jsonrpc": "2.0", "id": 3, "method": "tools/call",
    "params": {
        "name": "memory_add_episode",
        "arguments": {"group_id": "mcp-http-smoke", "name": "ep1", "source": "message", "content": "Alice works at Acme.", "reference_time": "2024-01-15T00:00:00Z"}
    }
}, sid)
assert st_c == 200 and not call["result"].get("isError", False), call
print("mcp_http_smoke.sh: PASS")
PY

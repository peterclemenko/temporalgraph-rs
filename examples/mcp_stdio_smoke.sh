#!/usr/bin/env bash
# Runnable MCP stdio smoke test matching `docs/mcp.md`.
set -euo pipefail

TMP_DIR="$(mktemp -d /tmp/temporalgraph-mcp-smoke-XXXXXX)"
LLM_PID=""

cleanup() {
    [ -n "$LLM_PID" ] && kill "$LLM_PID" 2>/dev/null || true
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

cargo build -p temporalgraph-server --no-default-features --features grafeo,mcp-stdio >/dev/null

LLM_PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"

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
        api_key: Some("test-key"),
        api_key_env: None,
        chat_model: "mock-chat",
        embedding_model: Some("mock-embed"),
        temperature: Some(0.0),
        timeout_ms: 5000,
        max_retries: 1,
        initial_backoff_ms: 50,
        max_backoff_ms: 200,
        use_json_schema_response_format: true,
    ),
    server: (bind_addr: "127.0.0.1:0", mcp_http_path: "/mcp", request_timeout_secs: 10),
    backend: (
        kind: Grafeo,
        neo4j_uri: "127.0.0.1:7687",
        neo4j_user: "neo4j",
        neo4j_password_env: "NEO4J_PASSWORD",
        falkordb_url: "redis://127.0.0.1:6379",
        falkordb_graph: "temporalgraph",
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

python3 - "$TMP_DIR/config.ron" <<'PY'
import json, subprocess, sys

mcp = subprocess.Popen(
    ["target/debug/temporalgraph-server", "--config", sys.argv[1], "--backend", "grafeo", "mcp-stdio"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
)
def send(obj):
    mcp.stdin.write(json.dumps(obj) + "\n")
    mcp.stdin.flush()
def recv():
    line = mcp.stdout.readline()
    assert line, "unexpected EOF on MCP stdout"
    return json.loads(line)

send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "0.1.0"}}})
assert recv()["id"] == 1

send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
tools = {t["name"] for t in recv()["result"]["tools"]}
assert {"memory_add_episode", "memory_search", "memory_entity_history", "memory_invalidate_fact", "memory_neighbors"}.issubset(tools)

send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "memory_add_episode", "arguments": {"group_id": "mcp-smoke", "name": "ep-1", "source": "message", "content": "Alice works at Acme.", "reference_time": "2024-01-15T00:00:00Z"}}})
assert not recv()["result"].get("isError", False)

send({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"group_id": "mcp-smoke", "query": "Alice works"}}})
hits = json.loads(recv()["result"]["content"][0]["text"])
edge_uuid, ent_uuid = hits[0]["edge"]["uuid"], hits[0]["edge"]["source_node_uuid"]

send({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "memory_entity_history", "arguments": {"group_id": "mcp-smoke", "entity_uuid": ent_uuid}}})
assert len(json.loads(recv()["result"]["content"][0]["text"])["edges"]) == 1

send({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "memory_neighbors", "arguments": {"group_id": "mcp-smoke", "center_node_uuid": ent_uuid, "max_hops": 1}}})
assert len(json.loads(recv()["result"]["content"][0]["text"])["nodes"]) == 2

send({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "memory_invalidate_fact", "arguments": {"group_id": "mcp-smoke", "edge_uuid": edge_uuid, "invalid_at": "2024-06-01T00:00:00Z"}}})
assert json.loads(recv()["result"]["content"][0]["text"])["invalidated"] is True

mcp.stdin.close()
assert mcp.wait(timeout=5) == 0
print("mcp_stdio_smoke.sh: PASS")
PY

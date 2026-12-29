#!/usr/bin/env bash
# Runnable REST smoke test matching `docs/rest.md`.
set -euo pipefail

TMP_DIR="$(mktemp -d /tmp/temporalgraph-rest-smoke-XXXXXX)"
LLM_PID=""
SRV_PID=""

cleanup() {
    [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null || true
    [ -n "$LLM_PID" ] && kill "$LLM_PID" 2>/dev/null || true
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

cargo build -p temporalgraph-server --no-default-features --features grafeo,rest >/dev/null

read -r LLM_PORT HTTP_PORT < <(python3 -c '
import socket
def fp():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p
print(fp(), fp())
')

cat >"$TMP_DIR/mock_openai.py" <<'PY'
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

python3 "$TMP_DIR/mock_openai.py" "$LLM_PORT" &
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
    server: (
        bind_addr: "127.0.0.1:${HTTP_PORT}",
        mcp_http_path: "/mcp",
        request_timeout_secs: 10,
    ),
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
    telemetry: (
        service_name: "temporalgraph-server",
        enable_otlp: false,
        otlp_endpoint: None,
    ),
    events: (
        topic_prefix: "temporalgraph",
        max_in_flight: 16,
        nats_url: None,
        nats_ingest_subject: "temporalgraph.episodes.*",
        mqtt_host: None,
        mqtt_port: None,
        mqtt_ingest_topic: "temporalgraph/episodes/+",
        kafka_brokers: None,
        kafka_group_id: "temporalgraph-events",
        kafka_ingest_topics: ["temporalgraph.episodes"],
    ),
)
RON

target/debug/temporalgraph-server --config "$TMP_DIR/config.ron" --backend grafeo serve --bind "127.0.0.1:${HTTP_PORT}" >"$TMP_DIR/server.log" 2>&1 &
SRV_PID=$!

BASE="http://127.0.0.1:${HTTP_PORT}"
for _ in $(seq 1 50); do
    if curl -sf "${BASE}/healthz" >/dev/null 2>&1; then
        break
    fi
    sleep 0.1
done

curl -sf "${BASE}/healthz" | grep -q '"ok"'
curl -sf "${BASE}/capabilities" | grep -q '"grafeo"'

IDEM_KEY="$(python3 -c 'import uuid; print(uuid.uuid4())')"
GROUP="rest-smoke-$(python3 -c 'import uuid; print(uuid.uuid4())')"

CODE1="$(curl -s -o "$TMP_DIR/ep1.json" -w '%{http_code}' -X POST "${BASE}/v1/groups/${GROUP}/episodes" \
    -H "Content-Type: application/json" -H "Idempotency-Key: ${IDEM_KEY}" \
    -d '{"name":"ep-1","source":"message","source_description":"hr-chat","content":"Alice works at Acme.","reference_time":"2024-01-15T00:00:00Z"}')"
[ "$CODE1" = "201" ]

CODE2="$(curl -s -o "$TMP_DIR/ep2.json" -w '%{http_code}' -X POST "${BASE}/v1/groups/${GROUP}/episodes" \
    -H "Content-Type: application/json" -H "Idempotency-Key: ${IDEM_KEY}" \
    -d '{"name":"ep-1","source":"message","content":"Alice works at Acme.","reference_time":"2024-01-15T00:00:00Z"}')"
[ "$CODE2" = "200" ]
grep -q '"deduplicated":true' "$TMP_DIR/ep2.json"

curl -sf -X POST "${BASE}/v1/groups/${GROUP}/search" \
    -H "Content-Type: application/json" \
    -d '{"query":"Alice works","as_of":"2024-03-01T00:00:00Z"}' >"$TMP_DIR/search.json"

read -r EDGE_UUID ENTITY_UUID < <(python3 -c "
import json
hits = json.load(open('$TMP_DIR/search.json'))
assert len(hits) == 1
print(hits[0]['edge']['uuid'], hits[0]['edge']['source_node_uuid'])
")

curl -sf "${BASE}/v1/groups/${GROUP}/entities/${ENTITY_UUID}/history?as_of=2024-03-01T00:00:00Z" | grep -q "$EDGE_UUID"
curl -sf -X POST "${BASE}/v1/groups/${GROUP}/neighbors" -H "Content-Type: application/json" \
    -d "{\"center_node_uuid\":\"${ENTITY_UUID}\",\"max_hops\":2}" | grep -q "$ENTITY_UUID"

curl -sf -X POST "${BASE}/v1/groups/${GROUP}/edges/${EDGE_UUID}/invalidate" \
    -H "Content-Type: application/json" -d '{"invalid_at":"2024-06-01T00:00:00Z"}' | grep -q '"invalidated":true'
curl -sf -X POST "${BASE}/v1/groups/${GROUP}/edges/${EDGE_UUID}/invalidate" \
    -H "Content-Type: application/json" -d '{"invalid_at":"2024-06-01T00:00:00Z"}' | grep -q '"invalidated":true'

CODE_BLANK="$(curl -s -o /dev/null -w '%{http_code}' -X POST "${BASE}/v1/groups/%20%20/search" \
    -H "Content-Type: application/json" -d '{"query":"test"}')"
[ "$CODE_BLANK" = "400" ]

echo "rest_smoke.sh: PASS"

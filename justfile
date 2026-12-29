default:
    @just --list

# Run pre-commit hooks on all files, including autoformatting
pre-commit-all:
    pre-commit run --all-files

# Run 'cargo run' on the server
run *ARGS:
    cargo run -p temporalgraph-server -- {{ARGS}}

# Check all workspace crates and targets
check:
    cargo check --workspace --all-targets

# Run temporalgraph-core unit and integration tests
test-core:
    cargo test -p temporalgraph-core

# Build temporalgraph-server for a specific backend (grafeo, neo4j, falkordb, dgraph)
build-server backend="grafeo":
    cargo build -p temporalgraph-server --no-default-features --features {{backend}},rest,mcp-stdio,mcp-http

# Build temporalgraph-server with all backends and transports
build-all:
    cargo build -p temporalgraph-server --features all-backends,rest,mcp-stdio,mcp-http

# Run Nix flake checks
nix-check:
    nix flake check

# Alias for nix-check
nix-flake-check:
    nix flake check

# Run integration tests for a specific backend (e.g. dgraph, neo4j, falkordb, grafeo)
test-integration backend="dgraph":
    @if [ "{{backend}}" = "dgraph" ]; then \
        just test-integration-dgraph; \
    elif [ "{{backend}}" = "neo4j" ]; then \
        just test-integration-neo4j; \
    elif [ "{{backend}}" = "falkordb" ]; then \
        just test-integration-falkordb; \
    elif [ "{{backend}}" = "grafeo" ]; then \
        just test-integration-grafeo; \
    else \
        cargo test -p temporalgraph-driver-{{backend}} --features integration -- --ignored --nocapture; \
    fi

# Run the embedded Grafeo integration contract suite
test-integration-grafeo:
    cargo test -p temporalgraph-driver-grafeo --features integration -- --nocapture

# Run all four backend integration suites sequentially and print a pass/fail summary
test-integration-all:
    #!/usr/bin/env bash
    set -u
    declare -A RESULTS
    BACKENDS=(grafeo neo4j falkordb dgraph)
    FAILED=0
    for backend in "${BACKENDS[@]}"; do
        echo "=== Running integration suite: ${backend} ==="
        if just "test-integration-${backend}"; then
            RESULTS["$backend"]="PASS"
        else
            RESULTS["$backend"]="FAIL"
            FAILED=1
        fi
    done
    echo ""
    echo "=== Integration Suite Summary ==="
    for backend in "${BACKENDS[@]}"; do
        printf "  %-10s %s\n" "${backend}:" "${RESULTS[$backend]}"
    done
    exit "$FAILED"

# Launch an isolated Neo4j instance, run neo4j_contract_suite, and tear down cleanly
test-integration-neo4j:
    #!/usr/bin/env bash
    set -euo pipefail
    DATA_DIR="$(mktemp -d /tmp/temporalgraph-neo4j-XXXXXX)"
    RUN_ID="$(basename "$DATA_DIR")"
    CTR_NAME="temporalgraph-neo4j-${RUN_ID}"
    NEO4J_USER="${NEO4J_USER:-neo4j}"
    NEO4J_PASSWORD="${NEO4J_PASSWORD:-testpass}"
    EXTERNAL_URI="${NEO4J_URI:-}"
    NEO4J_PID=""
    CONTAINER_TOOL=""

    cleanup() {
        if [ -n "$NEO4J_PID" ]; then
            kill "$NEO4J_PID" 2>/dev/null || true
            wait "$NEO4J_PID" 2>/dev/null || true
        fi
        if [ -n "$CONTAINER_TOOL" ]; then
            "$CONTAINER_TOOL" rm -f "$CTR_NAME" >/dev/null 2>&1 || true
        fi
        rm -rf "$DATA_DIR"
    }
    trap cleanup EXIT INT TERM

    if [ -n "$EXTERNAL_URI" ]; then
        NEO4J_URI="$EXTERNAL_URI"
        HOST_PORT="${NEO4J_URI#bolt://}"
        HOST_PORT="${HOST_PORT#neo4j://}"
        HOST_PORT="${HOST_PORT%%/*}"
        HOST="${HOST_PORT%%:*}"
        PORT="${HOST_PORT##*:}"
    elif command -v podman >/dev/null 2>&1 || command -v docker >/dev/null 2>&1; then
        if command -v podman >/dev/null 2>&1; then
            CONTAINER_TOOL="podman"
        else
            CONTAINER_TOOL="docker"
        fi
        "$CONTAINER_TOOL" rm -f "$CTR_NAME" >/dev/null 2>&1 || true
        "$CONTAINER_TOOL" run -d --rm --name "$CTR_NAME" \
            -p 127.0.0.1::7687 -p 127.0.0.1::7474 \
            -e "NEO4J_AUTH=${NEO4J_USER}/${NEO4J_PASSWORD}" \
            docker.io/library/neo4j:5 >/dev/null
        PORT_LINE="$("$CONTAINER_TOOL" port "$CTR_NAME" 7687 | head -n1)"
        HOST="127.0.0.1"
        PORT="${PORT_LINE##*:}"
        NEO4J_URI="bolt://127.0.0.1:${PORT}"
    elif command -v neo4j >/dev/null 2>&1; then
        HOST="127.0.0.1"
        PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()' 2>/dev/null || echo 7687)"
        NEO4J_URI="bolt://127.0.0.1:${PORT}"
        export NEO4J_HOME="$DATA_DIR"
        mkdir -p "$DATA_DIR/conf" "$DATA_DIR/data" "$DATA_DIR/logs"
        printf 'server.bolt.listen_address=%s:%s\n' "$HOST" "$PORT" > "$DATA_DIR/conf/neo4j.conf"
        neo4j-admin dbms set-initial-password "$NEO4J_PASSWORD" >/dev/null 2>&1 || true
        neo4j console >"$DATA_DIR/logs/neo4j.log" 2>&1 &
        NEO4J_PID=$!
    else
        echo "error: neither 'podman', 'docker', nor 'neo4j' is available in PATH" >&2
        exit 1
    fi

    echo "Waiting for Neo4j Bolt at ${HOST}:${PORT}..."
    READY=0
    for _ in $(seq 1 90); do
        if (echo >/dev/tcp/"$HOST"/"$PORT") >/dev/null 2>&1; then
            READY=1
            break
        fi
        sleep 0.5
    done
    if [ "$READY" -ne 1 ]; then
        echo "error: Neo4j Bolt did not become ready within 45s" >&2
        [ -f "$DATA_DIR/logs/neo4j.log" ] && tail -n 30 "$DATA_DIR/logs/neo4j.log" >&2 || true
        exit 1
    fi

    NEO4J_URI="$NEO4J_URI" NEO4J_USER="$NEO4J_USER" NEO4J_PASSWORD="$NEO4J_PASSWORD" \
        cargo test -p temporalgraph-driver-neo4j --features integration -- --ignored --nocapture

# Launch an isolated Dgraph Zero + Alpha instance, run dgraph_contract_suite, and tear down cleanly
test-integration-dgraph:
    #!/usr/bin/env bash
    set -euo pipefail
    DATA_DIR="$(mktemp -d /tmp/temporalgraph-dgraph-XXXXXX)"
    CTR_NAME="temporalgraph-dgraph-$(basename "$DATA_DIR")"
    EXTERNAL_ADDR="${DGRAPH_ADDR:-}"
    ZERO_PID=""
    ALPHA_PID=""
    CONTAINER_TOOL=""

    cleanup() {
        if [ -n "$ALPHA_PID" ]; then
            kill "$ALPHA_PID" 2>/dev/null || true
            wait "$ALPHA_PID" 2>/dev/null || true
        fi
        if [ -n "$ZERO_PID" ]; then
            kill "$ZERO_PID" 2>/dev/null || true
            wait "$ZERO_PID" 2>/dev/null || true
        fi
        if [ -n "$CONTAINER_TOOL" ]; then
            "$CONTAINER_TOOL" rm -f "$CTR_NAME" >/dev/null 2>&1 || true
        fi
        rm -rf "$DATA_DIR"
    }
    trap cleanup EXIT INT TERM

    if [ -n "$EXTERNAL_ADDR" ]; then
        DGRAPH_ADDR="$EXTERNAL_ADDR"
        HOST_PORT="${DGRAPH_ADDR#http://}"
        HOST_PORT="${HOST_PORT#https://}"
        HOST_PORT="${HOST_PORT%%/*}"
        HOST="${HOST_PORT%%:*}"
        PORT="${HOST_PORT##*:}"
        HTTP_PORT=""
    elif command -v dgraph >/dev/null 2>&1; then
        HOST="127.0.0.1"
        PORT=9080
        HTTP_PORT=8080
        DGRAPH_ADDR="http://127.0.0.1:${PORT}"
        dgraph zero --my=127.0.0.1:5080 --wal="$DATA_DIR/zw" >"$DATA_DIR/zero.log" 2>&1 &
        ZERO_PID=$!
        dgraph alpha --my=127.0.0.1:7080 --zero=127.0.0.1:5080 -p "$DATA_DIR/p" -w "$DATA_DIR/w" --security "whitelist=0.0.0.0/0" >"$DATA_DIR/alpha.log" 2>&1 &
        ALPHA_PID=$!
    elif command -v podman >/dev/null 2>&1 || command -v docker >/dev/null 2>&1; then
        if command -v podman >/dev/null 2>&1; then
            CONTAINER_TOOL="podman"
        else
            CONTAINER_TOOL="docker"
        fi
        "$CONTAINER_TOOL" rm -f "$CTR_NAME" >/dev/null 2>&1 || true
        "$CONTAINER_TOOL" run -d --rm --name "$CTR_NAME" \
            -p 127.0.0.1::9080 -p 127.0.0.1::8080 \
            docker.io/dgraph/standalone:latest >/dev/null
        PORT_LINE="$("$CONTAINER_TOOL" port "$CTR_NAME" 9080 | head -n1)"
        HTTP_PORT_LINE="$("$CONTAINER_TOOL" port "$CTR_NAME" 8080 | head -n1)"
        HOST="127.0.0.1"
        PORT="${PORT_LINE##*:}"
        HTTP_PORT="${HTTP_PORT_LINE##*:}"
        DGRAPH_ADDR="http://127.0.0.1:${PORT}"
    else
        echo "error: neither 'dgraph', 'podman', nor 'docker' is available in PATH" >&2
        exit 1
    fi

    echo "Waiting for Dgraph Alpha gRPC at ${HOST}:${PORT}..."
    READY=0
    for _ in $(seq 1 90); do
        if (echo >/dev/tcp/"$HOST"/"$PORT") >/dev/null 2>&1; then
            if [ -n "$HTTP_PORT" ] && command -v curl >/dev/null 2>&1; then
                if curl -sf "http://${HOST}:${HTTP_PORT}/health" >/dev/null 2>&1; then
                    READY=1
                    break
                fi
            else
                READY=1
                break
            fi
        fi
        sleep 0.5
    done
    if [ "$READY" -ne 1 ]; then
        echo "error: Dgraph Alpha did not become ready within 45s" >&2
        [ -f "$DATA_DIR/alpha.log" ] && tail -n 30 "$DATA_DIR/alpha.log" >&2 || true
        exit 1
    fi

    DGRAPH_ADDR="$DGRAPH_ADDR" cargo test -p temporalgraph-driver-dgraph --features integration -- --ignored --nocapture

# Launch an isolated FalkorDB instance, run falkordb_contract_suite, and tear down cleanly
test-integration-falkordb:
    #!/usr/bin/env bash
    set -euo pipefail
    DATA_DIR="$(mktemp -d /tmp/temporalgraph-falkordb-XXXXXX)"
    CTR_NAME="temporalgraph-falkordb-$(basename "$DATA_DIR")"
    EXTERNAL_URL="${FALKORDB_URL:-}"
    CONTAINER_TOOL=""

    cleanup() {
        if [ -n "$CONTAINER_TOOL" ]; then
            "$CONTAINER_TOOL" rm -f "$CTR_NAME" >/dev/null 2>&1 || true
        fi
        rm -rf "$DATA_DIR"
    }
    trap cleanup EXIT INT TERM

    if [ -n "$EXTERNAL_URL" ]; then
        FALKORDB_URL="$EXTERNAL_URL"
        HOST_PORT="${FALKORDB_URL#redis://}"
        HOST_PORT="${HOST_PORT#rediss://}"
        HOST_PORT="${HOST_PORT#*@}"
        HOST_PORT="${HOST_PORT%%/*}"
        HOST="${HOST_PORT%%:*}"
        PORT="${HOST_PORT##*:}"
    elif command -v podman >/dev/null 2>&1 || command -v docker >/dev/null 2>&1; then
        if command -v podman >/dev/null 2>&1; then
            CONTAINER_TOOL="podman"
        else
            CONTAINER_TOOL="docker"
        fi
        "$CONTAINER_TOOL" rm -f "$CTR_NAME" >/dev/null 2>&1 || true
        "$CONTAINER_TOOL" run -d --rm --name "$CTR_NAME" \
            -p 127.0.0.1::6379 \
            docker.io/falkordb/falkordb:latest >/dev/null
        PORT_LINE="$("$CONTAINER_TOOL" port "$CTR_NAME" 6379 | head -n1)"
        HOST="127.0.0.1"
        PORT="${PORT_LINE##*:}"
        FALKORDB_URL="redis://127.0.0.1:${PORT}"
    else
        echo "error: neither 'podman' nor 'docker' is available in PATH" >&2
        exit 1
    fi

    echo "Waiting for FalkorDB Redis at ${HOST}:${PORT}..."
    READY=0
    for _ in $(seq 1 60); do
        if (echo >/dev/tcp/"$HOST"/"$PORT") >/dev/null 2>&1; then
            READY=1
            break
        fi
        sleep 0.5
    done
    if [ "$READY" -ne 1 ]; then
        echo "error: FalkorDB did not become ready within 30s" >&2
        exit 1
    fi

    FALKORDB_URL="$FALKORDB_URL" cargo test -p temporalgraph-driver-falkordb --features integration -- --ignored --nocapture

# Run 'bacon' to run the project (auto-recompiles)
watch *ARGS:
    bacon --job run -- -- {{ ARGS }}

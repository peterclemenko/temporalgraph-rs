use temporalgraph_core::telemetry::{TelemetryGuard, TelemetrySettings};

use crate::config::TelemetryConfig;

/// Initializes `tracing` and optional OpenTelemetry OTLP trace + log export.
///
/// When `stdio_mode` is `true`, formatted logs are directed strictly to `stderr`
/// so `stdout` remains clean for MCP JSON-RPC.
pub fn init_telemetry(cfg: &TelemetryConfig, stdio_mode: bool) -> anyhow::Result<TelemetryGuard> {
    let settings = TelemetrySettings {
        service_name: cfg.service_name.clone(),
        enable_otlp: cfg.enable_otlp,
        otlp_endpoint: cfg.otlp_endpoint.clone(),
        stdio_mode,
        enable_fmt: true,
    };
    temporalgraph_core::telemetry::init_telemetry(&settings)
}

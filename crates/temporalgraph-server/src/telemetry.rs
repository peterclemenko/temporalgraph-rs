use anyhow::Context;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_otlp::WithExportConfig;
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use crate::config::TelemetryConfig;

/// Initializes `tracing` and optional OpenTelemetry OTLP span export.
///
/// When `stdio_mode` is `true`, formatted logs are directed strictly to `stderr`
/// so `stdout` remains clean for MCP JSON-RPC.
pub fn init_telemetry(
    cfg: &TelemetryConfig,
    stdio_mode: bool,
) -> anyhow::Result<Option<SdkTracerProvider>> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    let mut provider_out: Option<SdkTracerProvider> = None;

    let otel_layer = if cfg.enable_otlp {
        let endpoint = cfg
            .otlp_endpoint
            .as_deref()
            .unwrap_or("http://127.0.0.1:4317");
        let exporter = opentelemetry_otlp::SpanExporter::builder()
            .with_tonic()
            .with_endpoint(endpoint)
            .build()
            .context("failed to build OTLP span exporter")?;

        let provider = SdkTracerProvider::builder()
            .with_batch_exporter(exporter)
            .with_resource(
                Resource::builder()
                    .with_service_name(cfg.service_name.clone())
                    .build(),
            )
            .build();
        let tracer = provider.tracer(cfg.service_name.clone());
        provider_out = Some(provider);
        Some(tracing_opentelemetry::layer().with_tracer(tracer))
    } else {
        None
    };

    let base = tracing_subscriber::registry().with(filter).with(otel_layer);

    if stdio_mode {
        let fmt_layer = tracing_subscriber::fmt::layer()
            .with_writer(std::io::stderr)
            .with_ansi(false);
        let _ = base.with(fmt_layer).try_init();
    } else {
        let fmt_layer = tracing_subscriber::fmt::layer();
        let _ = base.with(fmt_layer).try_init();
    }

    Ok(provider_out)
}

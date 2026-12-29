//! OpenTelemetry-backed `tracing` subscriber, log bridge, and lifecycle guard.
//!
//! Bridges `tracing` spans (`tracing-opentelemetry`) and `tracing` events
//! (`opentelemetry-appender-tracing::layer::OpenTelemetryTracingBridge`) to
//! OTLP (`opentelemetry-otlp`), while keeping MCP `stdio` mode strictly on
//! `stderr` so `stdout` remains dedicated to JSON-RPC frames.

use anyhow::Context;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_appender_tracing::layer::OpenTelemetryTracingBridge;
use opentelemetry_otlp::WithExportConfig;
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::logs::SdkLoggerProvider;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Configuration for initializing `tracing` + OpenTelemetry export.
#[derive(Debug, Clone)]
pub struct TelemetrySettings {
    /// Logical service name attached to OpenTelemetry `Resource`.
    pub service_name: String,
    /// Whether OTLP trace & log export is enabled.
    pub enable_otlp: bool,
    /// Optional OTLP gRPC endpoint (falls back to `OTEL_EXPORTER_OTLP_ENDPOINT` or `http://127.0.0.1:4317`).
    pub otlp_endpoint: Option<String>,
    /// When `true`, formatted logs are written strictly to `stderr` without ANSI codes.
    pub stdio_mode: bool,
    /// Whether to attach a local `fmt` layer (always `stderr`-only when `stdio_mode` is `true`).
    pub enable_fmt: bool,
}

impl Default for TelemetrySettings {
    fn default() -> Self {
        Self {
            service_name: std::env::var("OTEL_SERVICE_NAME")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "temporalgraph".to_string()),
            enable_otlp: false,
            otlp_endpoint: None,
            stdio_mode: false,
            enable_fmt: true,
        }
    }
}

/// Guard that flushes and shuts down OpenTelemetry trace and log providers on drop.
#[derive(Default)]
pub struct TelemetryGuard {
    tracer_provider: Option<SdkTracerProvider>,
    logger_provider: Option<SdkLoggerProvider>,
}

impl TelemetryGuard {
    /// Creates a guard from explicit providers.
    pub fn new(
        tracer_provider: Option<SdkTracerProvider>,
        logger_provider: Option<SdkLoggerProvider>,
    ) -> Self {
        Self {
            tracer_provider,
            logger_provider,
        }
    }

    /// Flushes any buffered logs and spans without shutting down the providers.
    pub fn force_flush(&self) {
        if let Some(logger) = &self.logger_provider
            && let Err(err) = logger.force_flush()
        {
            tracing::warn!(error = ?err, "failed to force_flush OTLP logger provider");
        }
        if let Some(tracer) = &self.tracer_provider
            && let Err(err) = tracer.force_flush()
        {
            tracing::warn!(error = ?err, "failed to force_flush OTLP tracer provider");
        }
    }

    /// Flushes and shuts down log and trace providers in order.
    pub fn shutdown(&mut self) {
        self.force_flush();
        if let Some(logger) = self.logger_provider.take()
            && let Err(err) = logger.shutdown()
        {
            tracing::warn!(error = ?err, "failed to shutdown OTLP logger provider");
        }
        if let Some(tracer) = self.tracer_provider.take()
            && let Err(err) = tracer.shutdown()
        {
            tracing::warn!(error = ?err, "failed to shutdown OTLP tracer provider");
        }
    }
}

impl Drop for TelemetryGuard {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn otlp_enabled_from_env(settings: &TelemetrySettings) -> bool {
    if settings.enable_otlp {
        return true;
    }
    for key in [
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    ] {
        if std::env::var(key)
            .ok()
            .is_some_and(|v| !v.trim().is_empty())
        {
            return true;
        }
    }
    false
}

fn resolve_otlp_endpoint(settings: &TelemetrySettings) -> String {
    settings
        .otlp_endpoint
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| "http://127.0.0.1:4317".to_string())
}

/// Initializes the global `tracing` subscriber with OpenTelemetry span + log bridges.
///
/// - Bridges `log::*` records into `tracing` via `tracing_log::LogTracer`.
/// - When OTLP is enabled (via `settings.enable_otlp` or `OTEL_EXPORTER_OTLP_*` env vars),
///   exports both spans and logs over OTLP gRPC.
/// - When `settings.stdio_mode` is `true`, the `fmt` layer writes strictly to `stderr`
///   without ANSI escapes so `stdout` stays clean for MCP JSON-RPC.
pub fn init_telemetry(settings: &TelemetrySettings) -> anyhow::Result<TelemetryGuard> {
    let _ = tracing_log::LogTracer::init();

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    let (otel_trace_layer, otel_log_layer, tracer_provider, logger_provider) =
        if otlp_enabled_from_env(settings) {
            let endpoint = resolve_otlp_endpoint(settings);
            let resource = Resource::builder()
                .with_service_name(settings.service_name.clone())
                .build();

            let span_exporter = opentelemetry_otlp::SpanExporter::builder()
                .with_tonic()
                .with_endpoint(endpoint.clone())
                .build()
                .context("failed to build OTLP span exporter")?;
            let tracer_provider = SdkTracerProvider::builder()
                .with_batch_exporter(span_exporter)
                .with_resource(resource.clone())
                .build();
            let tracer = tracer_provider.tracer(settings.service_name.clone());

            let log_exporter = opentelemetry_otlp::LogExporter::builder()
                .with_tonic()
                .with_endpoint(endpoint)
                .build()
                .context("failed to build OTLP log exporter")?;
            let logger_provider = SdkLoggerProvider::builder()
                .with_batch_exporter(log_exporter)
                .with_resource(resource)
                .build();

            let trace_layer = tracing_opentelemetry::layer().with_tracer(tracer);
            let log_layer = OpenTelemetryTracingBridge::new(&logger_provider);

            (
                Some(trace_layer),
                Some(log_layer),
                Some(tracer_provider),
                Some(logger_provider),
            )
        } else {
            (None, None, None, None)
        };

    let fmt_stderr = if settings.stdio_mode {
        Some(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                .with_ansi(false),
        )
    } else {
        None
    };

    let fmt_default = if !settings.stdio_mode && settings.enable_fmt {
        Some(tracing_subscriber::fmt::layer())
    } else {
        None
    };

    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(otel_trace_layer)
        .with(otel_log_layer)
        .with(fmt_stderr)
        .with(fmt_default)
        .try_init();

    Ok(TelemetryGuard::new(tracer_provider, logger_provider))
}

/// Initializes a `stderr`-only `tracing` + OpenTelemetry subscriber for MCP `stdio` mode.
pub fn init_stdio_telemetry(service_name: &str) -> TelemetryGuard {
    let settings = TelemetrySettings {
        service_name: service_name.to_string(),
        stdio_mode: true,
        ..Default::default()
    };
    init_telemetry(&settings).unwrap_or_default()
}

/// Builds an isolated in-memory OpenTelemetry subscriber for unit/integration tests.
#[cfg(feature = "otel-testing")]
pub fn build_in_memory_subscriber(
    service_name: &str,
    stdio_mode: bool,
) -> (
    impl tracing::Subscriber + Send + Sync,
    opentelemetry_sdk::trace::InMemorySpanExporter,
    opentelemetry_sdk::logs::InMemoryLogExporter,
    TelemetryGuard,
) {
    let span_exporter = opentelemetry_sdk::trace::InMemorySpanExporter::default();
    let log_exporter = opentelemetry_sdk::logs::InMemoryLogExporter::default();
    let resource = Resource::builder()
        .with_service_name(service_name.to_string())
        .build();

    let tracer_provider = SdkTracerProvider::builder()
        .with_simple_exporter(span_exporter.clone())
        .with_resource(resource.clone())
        .build();
    let tracer = tracer_provider.tracer(service_name.to_string());

    let logger_provider = SdkLoggerProvider::builder()
        .with_simple_exporter(log_exporter.clone())
        .with_resource(resource)
        .build();

    let trace_layer = tracing_opentelemetry::layer().with_tracer(tracer);
    let log_layer = OpenTelemetryTracingBridge::new(&logger_provider);
    let fmt_stderr = if stdio_mode {
        Some(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                .with_ansi(false),
        )
    } else {
        None
    };

    let subscriber = tracing_subscriber::registry()
        .with(EnvFilter::new("info"))
        .with(trace_layer)
        .with(log_layer)
        .with(fmt_stderr);

    let guard = TelemetryGuard::new(Some(tracer_provider), Some(logger_provider));
    (subscriber, span_exporter, log_exporter, guard)
}

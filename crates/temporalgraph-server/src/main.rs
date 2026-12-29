mod config;
mod telemetry;

use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "rest")]
use std::time::Duration;

#[cfg(any(feature = "rest", feature = "mcp-http"))]
use anyhow::Context;
#[cfg(any(feature = "rest", feature = "mcp-http"))]
use axum::Router;
use clap::{Parser, Subcommand, ValueEnum};
use temporalgraph_core::{GraphDriver, InMemoryGraphDriver, LlmClient, TemporalEngine};
use temporalgraph_llm::OpenAiCompatibleClient;

use crate::config::{BackendKind, ServerConfig};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBackend {
    InMemory,
    Neo4j,
    FalkorDb,
    Dgraph,
    Grafeo,
}

impl From<CliBackend> for BackendKind {
    fn from(value: CliBackend) -> Self {
        match value {
            CliBackend::InMemory => BackendKind::InMemory,
            CliBackend::Neo4j => BackendKind::Neo4j,
            CliBackend::FalkorDb => BackendKind::FalkorDb,
            CliBackend::Dgraph => BackendKind::Dgraph,
            CliBackend::Grafeo => BackendKind::Grafeo,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBroker {
    Nats,
    Mqtt,
    Kafka,
}

#[derive(Debug, Parser)]
#[command(
    name = "temporalgraph-server",
    version,
    about = "TemporalGraph unified server"
)]
struct Cli {
    /// Path to RON configuration file.
    #[arg(
        long,
        env = "TEMPORALGRAPH_CONFIG",
        default_value = "config/temporalgraph.ron"
    )]
    config: PathBuf,

    /// Override the configured graph backend.
    #[arg(long, value_enum)]
    backend: Option<CliBackend>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Serve HTTP REST API and/or MCP Streamable HTTP endpoints.
    Serve {
        /// Override HTTP bind address (e.g. `127.0.0.1:8080`).
        #[arg(long)]
        bind: Option<String>,
        /// Override MCP Streamable HTTP mount path (e.g. `/mcp`).
        #[arg(long)]
        mcp_http_path: Option<String>,
    },
    /// Run MCP server over stdio (tracing directed strictly to stderr).
    McpStdio,
    /// Run standalone event bridge consumer loop.
    Events {
        /// Event broker to connect to.
        #[arg(long, value_enum)]
        broker: CliBroker,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let mut cfg = ServerConfig::load_or_default(&cli.config)?;
    if let Some(b) = cli.backend {
        cfg.backend.kind = b.into();
    }

    let command = cli.command.unwrap_or(Command::Serve {
        bind: None,
        mcp_http_path: None,
    });
    let stdio_mode = matches!(command, Command::McpStdio);
    let mut telemetry_guard = telemetry::init_telemetry(&cfg.telemetry, stdio_mode)?;

    let llm = Arc::new(OpenAiCompatibleClient::new(cfg.llm.clone())?);

    let result = dispatch_backend(cfg, llm, command).await;

    telemetry_guard.shutdown();

    result
}

async fn dispatch_backend(
    cfg: ServerConfig,
    llm: Arc<OpenAiCompatibleClient>,
    command: Command,
) -> anyhow::Result<()> {
    match cfg.backend.kind {
        BackendKind::InMemory => {
            let driver = Arc::new(InMemoryGraphDriver::new());
            let engine = Arc::new(TemporalEngine::new(driver, llm));
            run_command(cfg, engine, command).await
        }
        #[cfg(feature = "neo4j")]
        BackendKind::Neo4j => {
            let password = std::env::var(&cfg.backend.neo4j_password_env)
                .unwrap_or_else(|_| "password".to_string());
            let driver = Arc::new(
                temporalgraph_driver_neo4j::Neo4jDriver::connect(
                    temporalgraph_driver_neo4j::Neo4jConfig {
                        uri: cfg.backend.neo4j_uri.clone(),
                        user: cfg.backend.neo4j_user.clone(),
                        password,
                        ..Default::default()
                    },
                )
                .await?,
            );
            let engine = Arc::new(TemporalEngine::new(driver, llm));
            run_command(cfg, engine, command).await
        }
        #[cfg(not(feature = "neo4j"))]
        BackendKind::Neo4j => {
            anyhow::bail!("neo4j backend requested but `neo4j` feature is disabled")
        }

        #[cfg(feature = "falkordb")]
        BackendKind::FalkorDb => {
            let driver = Arc::new(
                temporalgraph_driver_falkordb::FalkorDbDriver::connect(
                    temporalgraph_driver_falkordb::FalkorDbConfig {
                        url: cfg.backend.falkordb_url.clone(),
                        graph_name: cfg.backend.falkordb_graph.clone(),
                        ..Default::default()
                    },
                )
                .await?,
            );
            let engine = Arc::new(TemporalEngine::new(driver, llm));
            run_command(cfg, engine, command).await
        }
        #[cfg(not(feature = "falkordb"))]
        BackendKind::FalkorDb => {
            anyhow::bail!("falkordb backend requested but `falkordb` feature is disabled")
        }

        #[cfg(feature = "dgraph")]
        BackendKind::Dgraph => {
            let driver = Arc::new(
                temporalgraph_driver_dgraph::DgraphDriver::connect(
                    temporalgraph_driver_dgraph::DgraphConfig {
                        endpoint: cfg.backend.dgraph_endpoint.clone(),
                    },
                )
                .await?,
            );
            let engine = Arc::new(TemporalEngine::new(driver, llm));
            run_command(cfg, engine, command).await
        }
        #[cfg(not(feature = "dgraph"))]
        BackendKind::Dgraph => {
            anyhow::bail!("dgraph backend requested but `dgraph` feature is disabled")
        }

        #[cfg(feature = "grafeo")]
        BackendKind::Grafeo => {
            let driver = Arc::new(temporalgraph_driver_grafeo::GrafeoDriver::open(
                temporalgraph_driver_grafeo::GrafeoConfig {
                    data_dir: cfg.backend.grafeo_data_dir.clone(),
                    ..Default::default()
                },
            )?);
            let engine = Arc::new(TemporalEngine::new(driver, llm));
            run_command(cfg, engine, command).await
        }
        #[cfg(not(feature = "grafeo"))]
        BackendKind::Grafeo => {
            anyhow::bail!("grafeo backend requested but `grafeo` feature is disabled")
        }
    }
}

async fn run_command<D: GraphDriver + 'static, L: LlmClient + 'static>(
    cfg: ServerConfig,
    engine: Arc<TemporalEngine<D, L>>,
    command: Command,
) -> anyhow::Result<()> {
    match command {
        Command::Serve {
            bind,
            mcp_http_path,
        } => {
            #[cfg(not(feature = "mcp-http"))]
            let _ = mcp_http_path;
            #[cfg(not(any(feature = "rest", feature = "mcp-http")))]
            {
                let _ = (bind, &engine, &cfg);
                anyhow::bail!("`serve` requires either `rest` or `mcp-http` feature to be enabled");
            }

            #[cfg(any(feature = "rest", feature = "mcp-http"))]
            {
                let bind_addr = bind.unwrap_or_else(|| cfg.server.bind_addr.clone());
                #[allow(unused_mut)]
                let mut app = Router::new();

                #[cfg(feature = "rest")]
                {
                    let http_cfg = temporalgraph_http::HttpConfig {
                        request_timeout: Duration::from_secs(cfg.server.request_timeout_secs),
                    };
                    app = app.merge(temporalgraph_http::router_with_config(
                        engine.clone(),
                        http_cfg,
                    ));
                }

                #[cfg(feature = "mcp-http")]
                {
                    let mcp_path =
                        mcp_http_path.unwrap_or_else(|| cfg.server.mcp_http_path.clone());
                    let mcp_service = temporalgraph_mcp::streamable_http_service(
                        engine.clone(),
                        temporalgraph_mcp::StreamableHttpServerConfig::default(),
                    );
                    app = app.nest_service(&mcp_path, mcp_service);
                }

                let listener = tokio::net::TcpListener::bind(&bind_addr)
                    .await
                    .with_context(|| format!("failed to bind {bind_addr}"))?;
                tracing::info!(%bind_addr, "temporalgraph-server listening");
                axum::serve(listener, app)
                    .with_graceful_shutdown(async {
                        let _ = tokio::signal::ctrl_c().await;
                        tracing::info!("shutdown signal received; draining HTTP server");
                    })
                    .await?;
                Ok(())
            }
        }
        Command::McpStdio => {
            #[cfg(feature = "mcp-stdio")]
            {
                temporalgraph_mcp::serve_stdio(engine)
                    .await
                    .map_err(|e| anyhow::anyhow!("mcp stdio error: {e}"))?;
                Ok(())
            }
            #[cfg(not(feature = "mcp-stdio"))]
            {
                let _ = engine;
                anyhow::bail!("`mcp-stdio` subcommand requires the `mcp-stdio` feature");
            }
        }
        Command::Events { broker } => run_events_bridge(cfg, engine, broker).await,
    }
}

async fn run_events_bridge<D: GraphDriver + 'static, L: LlmClient + 'static>(
    cfg: ServerConfig,
    engine: Arc<TemporalEngine<D, L>>,
    broker: CliBroker,
) -> anyhow::Result<()> {
    let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    match broker {
        CliBroker::Nats => {
            #[cfg(feature = "events-nats")]
            {
                let url = cfg
                    .events
                    .nats_url
                    .clone()
                    .unwrap_or_else(|| "nats://127.0.0.1:4222".to_string());
                let publisher =
                    Arc::new(temporalgraph_events::nats::NatsPublisher::connect(&url).await?);
                let mut consumer = temporalgraph_events::nats::NatsSubscriber::connect(
                    temporalgraph_events::nats::NatsConfig {
                        url,
                        ingest_subject: cfg.events.nats_ingest_subject.clone(),
                    },
                )
                .await?;
                let bridge = temporalgraph_events::EventBridge::new(
                    engine,
                    publisher,
                    temporalgraph_events::EventBridgeConfig {
                        topic_prefix: cfg.events.topic_prefix.clone(),
                        max_in_flight: cfg.events.max_in_flight,
                        ..Default::default()
                    },
                );
                bridge.run_consumer_loop(&mut consumer, shutdown_rx).await?;
                Ok(())
            }
            #[cfg(not(feature = "events-nats"))]
            {
                let _ = (cfg, engine, shutdown_rx);
                anyhow::bail!("NATS broker requested but `events-nats` feature is disabled");
            }
        }
        CliBroker::Mqtt => {
            #[cfg(feature = "events-mqtt")]
            {
                let mqtt_cfg = temporalgraph_events::mqtt::MqttConfig {
                    host: cfg
                        .events
                        .mqtt_host
                        .clone()
                        .unwrap_or_else(|| "127.0.0.1".to_string()),
                    port: cfg.events.mqtt_port.unwrap_or(1883),
                    client_id: "temporalgraph-server".to_string(),
                    ingest_topic: cfg.events.mqtt_ingest_topic.clone(),
                };
                let publisher = Arc::new(temporalgraph_events::mqtt::MqttPublisher::connect(
                    &mqtt_cfg,
                ));
                let mut consumer =
                    temporalgraph_events::mqtt::MqttConsumer::connect(mqtt_cfg).await?;
                let bridge = temporalgraph_events::EventBridge::new(
                    engine,
                    publisher,
                    temporalgraph_events::EventBridgeConfig {
                        topic_prefix: cfg.events.topic_prefix.clone(),
                        max_in_flight: cfg.events.max_in_flight,
                        ..Default::default()
                    },
                );
                bridge.run_consumer_loop(&mut consumer, shutdown_rx).await?;
                Ok(())
            }
            #[cfg(not(feature = "events-mqtt"))]
            {
                let _ = (cfg, engine, shutdown_rx);
                anyhow::bail!("MQTT broker requested but `events-mqtt` feature is disabled");
            }
        }
        CliBroker::Kafka => {
            #[cfg(feature = "events-kafka")]
            {
                let kafka_cfg = temporalgraph_events::kafka::KafkaConfig {
                    brokers: cfg
                        .events
                        .kafka_brokers
                        .clone()
                        .unwrap_or_else(|| "127.0.0.1:9092".to_string()),
                    group_id: cfg.events.kafka_group_id.clone(),
                    ingest_topics: cfg.events.kafka_ingest_topics.clone(),
                };
                let publisher = Arc::new(temporalgraph_events::kafka::KafkaPublisher::connect(
                    &kafka_cfg,
                )?);
                let mut consumer = temporalgraph_events::kafka::KafkaConsumer::connect(&kafka_cfg)?;
                let bridge = temporalgraph_events::EventBridge::new(
                    engine,
                    publisher,
                    temporalgraph_events::EventBridgeConfig {
                        topic_prefix: cfg.events.topic_prefix.clone(),
                        max_in_flight: cfg.events.max_in_flight,
                        ..Default::default()
                    },
                );
                bridge.run_consumer_loop(&mut consumer, shutdown_rx).await?;
                Ok(())
            }
            #[cfg(not(feature = "events-kafka"))]
            {
                let _ = (cfg, engine, shutdown_rx);
                anyhow::bail!("Kafka broker requested but `events-kafka` feature is disabled");
            }
        }
    }
}

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use temporalgraph_llm::LlmEndpointConfig;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendKind {
    InMemory,
    Neo4j,
    FalkorDb,
    Dgraph,
    Grafeo,
}

impl Default for BackendKind {
    fn default() -> Self {
        Self::InMemory
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpServerConfig {
    pub bind_addr: String,
    pub mcp_http_path: String,
    pub request_timeout_secs: u64,
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".to_string(),
            mcp_http_path: "/mcp".to_string(),
            request_timeout_secs: 30,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendConfig {
    #[serde(default)]
    pub kind: BackendKind,
    #[serde(default = "default_neo4j_uri")]
    pub neo4j_uri: String,
    #[serde(default = "default_neo4j_user")]
    pub neo4j_user: String,
    #[serde(default = "default_neo4j_password_env")]
    pub neo4j_password_env: String,
    #[serde(default = "default_falkordb_url")]
    pub falkordb_url: String,
    #[serde(default = "default_falkordb_graph")]
    pub falkordb_graph: String,
    #[serde(default = "default_dgraph_endpoint")]
    pub dgraph_endpoint: String,
    #[serde(default)]
    pub grafeo_data_dir: Option<PathBuf>,
}

fn default_neo4j_uri() -> String {
    "127.0.0.1:7687".to_string()
}
fn default_neo4j_user() -> String {
    "neo4j".to_string()
}
fn default_neo4j_password_env() -> String {
    "NEO4J_PASSWORD".to_string()
}
fn default_falkordb_url() -> String {
    "redis://127.0.0.1:6379".to_string()
}
fn default_falkordb_graph() -> String {
    "temporalgraph".to_string()
}
fn default_dgraph_endpoint() -> String {
    "http://127.0.0.1:9080".to_string()
}

impl Default for BackendConfig {
    fn default() -> Self {
        Self {
            kind: BackendKind::InMemory,
            neo4j_uri: default_neo4j_uri(),
            neo4j_user: default_neo4j_user(),
            neo4j_password_env: default_neo4j_password_env(),
            falkordb_url: default_falkordb_url(),
            falkordb_graph: default_falkordb_graph(),
            dgraph_endpoint: default_dgraph_endpoint(),
            grafeo_data_dir: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryConfig {
    #[serde(default = "default_service_name")]
    pub service_name: String,
    #[serde(default)]
    pub enable_otlp: bool,
    #[serde(default)]
    pub otlp_endpoint: Option<String>,
}

fn default_service_name() -> String {
    "temporalgraph-server".to_string()
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            service_name: default_service_name(),
            enable_otlp: false,
            otlp_endpoint: Some("http://127.0.0.1:4317".to_string()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventsConfig {
    #[serde(default = "default_topic_prefix")]
    pub topic_prefix: String,
    #[serde(default = "default_max_in_flight")]
    pub max_in_flight: usize,
    #[serde(default)]
    pub nats_url: Option<String>,
    #[serde(default = "default_nats_subject")]
    pub nats_ingest_subject: String,
    #[serde(default)]
    pub mqtt_host: Option<String>,
    #[serde(default)]
    pub mqtt_port: Option<u16>,
    #[serde(default = "default_mqtt_topic")]
    pub mqtt_ingest_topic: String,
    #[serde(default)]
    pub kafka_brokers: Option<String>,
    #[serde(default = "default_kafka_group")]
    pub kafka_group_id: String,
    #[serde(default = "default_kafka_topics")]
    pub kafka_ingest_topics: Vec<String>,
}

fn default_topic_prefix() -> String {
    "temporalgraph".to_string()
}
fn default_max_in_flight() -> usize {
    64
}
fn default_nats_subject() -> String {
    "temporalgraph.episodes.*".to_string()
}
fn default_mqtt_topic() -> String {
    "temporalgraph/episodes/+".to_string()
}
fn default_kafka_group() -> String {
    "temporalgraph-events".to_string()
}
fn default_kafka_topics() -> Vec<String> {
    vec!["temporalgraph.episodes".to_string()]
}

impl Default for EventsConfig {
    fn default() -> Self {
        Self {
            topic_prefix: default_topic_prefix(),
            max_in_flight: default_max_in_flight(),
            nats_url: Some("nats://127.0.0.1:4222".to_string()),
            nats_ingest_subject: default_nats_subject(),
            mqtt_host: Some("127.0.0.1".to_string()),
            mqtt_port: Some(1883),
            mqtt_ingest_topic: default_mqtt_topic(),
            kafka_brokers: Some("127.0.0.1:9092".to_string()),
            kafka_group_id: default_kafka_group(),
            kafka_ingest_topics: default_kafka_topics(),
        }
    }
}

/// Top-level RON configuration for `temporalgraph-server`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ServerConfig {
    #[serde(default)]
    pub llm: LlmEndpointConfig,
    #[serde(default)]
    pub server: HttpServerConfig,
    #[serde(default)]
    pub backend: BackendConfig,
    #[serde(default)]
    pub telemetry: TelemetryConfig,
    #[serde(default)]
    pub events: EventsConfig,
}

impl ServerConfig {
    /// Parses [`ServerConfig`] from a RON string.
    pub fn from_ron_str(raw: &str) -> anyhow::Result<Self> {
        let cfg: Self = ron::from_str(raw).context("failed to parse RON server config")?;
        cfg.llm.validate()?;
        Ok(cfg)
    }

    /// Loads [`ServerConfig`] from a RON file if it exists, or returns `Default` when missing.
    pub fn load_or_default(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = path.as_ref();
        if !path.exists() {
            tracing::info!(?path, "RON config file not found; using defaults");
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        Self::from_ron_str(&raw)
    }
}

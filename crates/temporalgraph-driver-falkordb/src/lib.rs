//! FalkorDB OpenCypher-over-Redis/RESP [`GraphDriver`] implementation.
//!
//! Executes parameterized OpenCypher queries via `GRAPH.QUERY`, enforces `group_id` isolation
//! on all reads and writes, and creates property and fulltext indexes.

use std::collections::{BTreeSet, HashMap, HashSet};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use redis::Value as RedisValue;
use redis::aio::{ConnectionManager, ConnectionManagerConfig};
use serde::{Deserialize, Serialize};
use temporalgraph_core::{
    CommunityNode, CoreError, DriverCapabilities, EntityEdge, EntityNode, EpisodeSource,
    EpisodicEdge, EpisodicNode, GraphDriver, Subgraph,
};
use tokio::sync::RwLock;
use uuid::Uuid;

fn default_graph_name() -> String {
    "temporalgraph".to_string()
}

fn default_vector_dimensions() -> usize {
    1536
}

/// Configuration for connecting to FalkorDB over Redis/RESP.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FalkorDbConfig {
    /// Redis/FalkorDB connection URL (e.g., `"redis://127.0.0.1:6379"`).
    pub url: String,
    /// Graph key name inside FalkorDB.
    #[serde(default = "default_graph_name")]
    pub graph_name: String,
    /// Vector index dimensionality for `fact_embedding`.
    #[serde(default = "default_vector_dimensions")]
    pub vector_dimensions: usize,
}

impl Default for FalkorDbConfig {
    fn default() -> Self {
        Self {
            url: "redis://127.0.0.1:6379".to_string(),
            graph_name: default_graph_name(),
            vector_dimensions: default_vector_dimensions(),
        }
    }
}

/// FalkorDB [`GraphDriver`] backed by `redis::aio::ConnectionManager`.
pub struct FalkorDbDriver {
    conn: ConnectionManager,
    config: FalkorDbConfig,
    indexed_graphs: RwLock<HashSet<String>>,
}

impl FalkorDbDriver {
    /// Connects to FalkorDB using `config` with automatic reconnect/retry configuration
    /// for concurrent search fan-out.
    pub async fn connect(config: FalkorDbConfig) -> Result<Self, CoreError> {
        let client = redis::Client::open(config.url.as_str())
            .map_err(|e| CoreError::Driver(format!("falkordb client error: {e}")))?;
        let mgr_cfg = ConnectionManagerConfig::new().set_number_of_retries(4);
        let conn = ConnectionManager::new_with_config(client, mgr_cfg)
            .await
            .map_err(|e| CoreError::Driver(format!("falkordb connect error: {e}")))?;
        Ok(Self {
            conn,
            config,
            indexed_graphs: RwLock::new(HashSet::new()),
        })
    }

    /// Returns the graph key for `group_id`, isolating each group's namespace.
    pub fn graph_key_for_group(&self, group_id: &str) -> String {
        format!("{}:{group_id}", self.config.graph_name)
    }

    /// Returns the OpenCypher index creation statements for `vector_dimensions`.
    pub fn index_statements_for_dims(vector_dimensions: usize) -> Vec<String> {
        vec![
            "CREATE INDEX FOR (e:Episodic) ON (e.group_id, e.uuid)".to_string(),
            "CREATE INDEX FOR (n:Entity) ON (n.group_id, n.uuid)".to_string(),
            "CREATE INDEX FOR (n:Entity) ON (n.group_id, n.name)".to_string(),
            "CREATE FULLTEXT INDEX FOR (n:Entity) ON (n.name, n.summary)".to_string(),
            format!(
                "CREATE VECTOR INDEX FOR ()-[r:RELATES_TO]-() ON (r.fact_embedding) \
                 OPTIONS {{ dimension: {vector_dimensions}, similarityFunction: 'cosine' }}"
            ),
        ]
    }

    /// Returns the OpenCypher index creation statements used by [`FalkorDbDriver::ensure_indexes`].
    pub fn index_statements(&self) -> Vec<String> {
        Self::index_statements_for_dims(self.config.vector_dimensions)
    }

    /// Creates property, fulltext, and vector indexes on the base FalkorDB graph.
    pub async fn ensure_indexes(&self) -> Result<(), CoreError> {
        self.ensure_indexes_on(&self.config.graph_name).await
    }

    /// Creates property, fulltext, and vector indexes on the isolated graph key for `group_id`.
    pub async fn ensure_indexes_for_group(&self, group_id: &str) -> Result<(), CoreError> {
        let key = self.graph_key_for_group(group_id);
        {
            let guard = self.indexed_graphs.read().await;
            if guard.contains(&key) {
                return Ok(());
            }
        }
        self.ensure_indexes_on(&key).await?;
        self.indexed_graphs.write().await.insert(key);
        Ok(())
    }

    async fn ensure_indexes_on(&self, graph_key: &str) -> Result<(), CoreError> {
        for stmt in self.index_statements() {
            if let Err(err) = self.graph_query_on(graph_key, &stmt).await {
                let msg = err.to_string();
                if !msg.contains("already indexed") && !msg.contains("already exists") {
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// Deletes the isolated FalkorDB graph key for `group_id` (intended for test teardown).
    pub async fn delete_group_graph(&self, group_id: &str) -> Result<(), CoreError> {
        self.delete_graph_key(&self.graph_key_for_group(group_id))
            .await
    }

    /// Deletes the base configured FalkorDB graph key (`GRAPH.DELETE`).
    pub async fn delete_graph(&self) -> Result<(), CoreError> {
        self.delete_graph_key(&self.config.graph_name).await
    }

    async fn delete_graph_key(&self, graph_key: &str) -> Result<(), CoreError> {
        let mut conn = self.conn.clone();
        let res: redis::RedisResult<RedisValue> = redis::cmd("GRAPH.DELETE")
            .arg(graph_key)
            .query_async(&mut conn)
            .await;
        if let Err(err) = res {
            let msg = err.to_string();
            if !msg.contains("not found") && !msg.contains("ERR") {
                return Err(CoreError::Driver(format!(
                    "falkordb GRAPH.DELETE error: {err}"
                )));
            }
        }
        self.indexed_graphs.write().await.remove(graph_key);
        Ok(())
    }

    async fn graph_query_for_group(
        &self,
        group_id: &str,
        cypher: &str,
    ) -> Result<Vec<RedisValue>, CoreError> {
        let key = self.graph_key_for_group(group_id);
        self.graph_query_on(&key, cypher).await
    }

    async fn graph_query_on(
        &self,
        graph_key: &str,
        cypher: &str,
    ) -> Result<Vec<RedisValue>, CoreError> {
        let mut conn = self.conn.clone();
        let val: RedisValue = redis::cmd("GRAPH.QUERY")
            .arg(graph_key)
            .arg(cypher)
            .query_async(&mut conn)
            .await
            .map_err(|e| {
                // Scrub raw Cypher / query parameter values from error logs while keeping trace context.
                tracing::error!(graph_key = %graph_key, error = %e, "falkordb GRAPH.QUERY failed");
                CoreError::Driver(format!("falkordb GRAPH.QUERY error: {e}"))
            })?;

        match val {
            RedisValue::Array(items) => Ok(items),
            other => Err(CoreError::Driver(format!(
                "unexpected FalkorDB response type: {other:?}"
            ))),
        }
    }
}

/// Formats a `serde_json::Value` map of parameters into FalkorDB's `CYPHER k=v ...` prefix.
pub fn format_cypher_with_params(
    params: &[(&str, serde_json::Value)],
    cypher: &str,
) -> Result<String, CoreError> {
    if params.is_empty() {
        return Ok(cypher.to_string());
    }
    let mut prefix = String::from("CYPHER ");
    for (i, (k, v)) in params.iter().enumerate() {
        if i > 0 {
            prefix.push(' ');
        }
        prefix.push_str(k);
        prefix.push('=');
        prefix.push_str(&serde_json::to_string(v)?);
    }
    prefix.push(' ');
    prefix.push_str(cypher);
    Ok(prefix)
}

fn redis_val_to_string(val: &RedisValue) -> Option<String> {
    match val {
        RedisValue::BulkString(bytes) => String::from_utf8(bytes.clone()).ok(),
        RedisValue::SimpleString(s) => Some(s.clone()),
        RedisValue::Int(i) => Some(i.to_string()),
        RedisValue::Double(d) => Some(d.to_string()),
        _ => None,
    }
}

fn extract_rows(resp: &[RedisValue]) -> Vec<Vec<RedisValue>> {
    // FalkorDB GRAPH.QUERY returns [header, rows, stats] (or [rows, stats] for writes).
    if resp.len() >= 3
        && let RedisValue::Array(rows) = &resp[1]
    {
        return rows
            .iter()
            .filter_map(|r| match r {
                RedisValue::Array(cols) => Some(cols.clone()),
                _ => None,
            })
            .collect();
    }
    Vec::new()
}

fn parse_uuid(s: &str) -> Result<Uuid, CoreError> {
    Uuid::parse_str(s).map_err(|e| CoreError::Driver(format!("invalid uuid '{s}': {e}")))
}

fn parse_dt(s: &str) -> Result<DateTime<Utc>, CoreError> {
    DateTime::parse_from_rfc3339(s)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| CoreError::Driver(format!("invalid rfc3339 timestamp '{s}': {e}")))
}

fn parse_opt_dt(s: Option<String>) -> Result<Option<DateTime<Utc>>, CoreError> {
    match s {
        Some(v) if !v.is_empty() => Ok(Some(parse_dt(&v)?)),
        _ => Ok(None),
    }
}

fn source_to_str(src: EpisodeSource) -> &'static str {
    match src {
        EpisodeSource::Text => "text",
        EpisodeSource::Message => "message",
        EpisodeSource::Json => "json",
    }
}

fn str_to_source(s: &str) -> EpisodeSource {
    match s {
        "message" => EpisodeSource::Message,
        "json" => EpisodeSource::Json,
        _ => EpisodeSource::Text,
    }
}

fn row_to_episode(cols: &[RedisValue]) -> Result<EpisodicNode, CoreError> {
    let json_str = cols
        .first()
        .and_then(redis_val_to_string)
        .ok_or_else(|| CoreError::Driver("missing episode payload".to_string()))?;
    let v: serde_json::Value = serde_json::from_str(&json_str)?;
    Ok(EpisodicNode {
        uuid: parse_uuid(v["uuid"].as_str().unwrap_or_default())?,
        group_id: v["group_id"].as_str().unwrap_or_default().to_string(),
        name: v["name"].as_str().unwrap_or_default().to_string(),
        source: str_to_source(v["source"].as_str().unwrap_or("text")),
        source_description: v["source_description"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
        content: v["content"].as_str().unwrap_or_default().to_string(),
        valid_at: parse_dt(v["valid_at"].as_str().unwrap_or_default())?,
        invalid_at: parse_opt_dt(v["invalid_at"].as_str().map(str::to_string))?,
        created_at: parse_dt(v["created_at"].as_str().unwrap_or_default())?,
        expired_at: parse_opt_dt(v["expired_at"].as_str().map(str::to_string))?,
        entity_edges: serde_json::from_value(v["entity_edges"].clone()).unwrap_or_default(),
    })
}

fn row_to_entity(cols: &[RedisValue]) -> Result<EntityNode, CoreError> {
    let json_str = cols
        .first()
        .and_then(redis_val_to_string)
        .ok_or_else(|| CoreError::Driver("missing entity payload".to_string()))?;
    let v: serde_json::Value = serde_json::from_str(&json_str)?;
    Ok(EntityNode {
        uuid: parse_uuid(v["uuid"].as_str().unwrap_or_default())?,
        group_id: v["group_id"].as_str().unwrap_or_default().to_string(),
        name: v["name"].as_str().unwrap_or_default().to_string(),
        labels: serde_json::from_value(v["labels"].clone()).unwrap_or_default(),
        summary: v["summary"].as_str().unwrap_or_default().to_string(),
        attributes: v["attributes"].clone(),
        name_embedding: serde_json::from_value(v["name_embedding"].clone()).ok(),
        valid_at: parse_dt(v["valid_at"].as_str().unwrap_or_default())?,
        invalid_at: parse_opt_dt(v["invalid_at"].as_str().map(str::to_string))?,
        created_at: parse_dt(v["created_at"].as_str().unwrap_or_default())?,
        expired_at: parse_opt_dt(v["expired_at"].as_str().map(str::to_string))?,
    })
}

fn strip_reserved_edge_keys(mut attrs: serde_json::Value) -> serde_json::Value {
    const RESERVED: &[&str] = &[
        "uuid",
        "group_id",
        "source_node_uuid",
        "target_node_uuid",
        "fact_embedding",
        "valid_at",
        "invalid_at",
        "created_at",
        "expired_at",
    ];
    if let Some(obj) = attrs.as_object_mut() {
        for key in RESERVED {
            obj.remove(*key);
        }
    }
    attrs
}

fn row_to_entity_edge(cols: &[RedisValue]) -> Result<EntityEdge, CoreError> {
    row_to_entity_edge_with_endpoints(cols, false)
}

fn row_to_entity_edge_with_endpoints(
    cols: &[RedisValue],
    read_endpoints: bool,
) -> Result<EntityEdge, CoreError> {
    let json_str = cols
        .first()
        .and_then(redis_val_to_string)
        .ok_or_else(|| CoreError::Driver("missing edge payload".to_string()))?;
    let v: serde_json::Value = serde_json::from_str(&json_str)?;
    let source_node_uuid = if read_endpoints {
        match cols.get(1).and_then(redis_val_to_string) {
            Some(s) if !s.is_empty() => parse_uuid(&s)?,
            _ => parse_uuid(v["source_node_uuid"].as_str().unwrap_or_default())?,
        }
    } else {
        parse_uuid(v["source_node_uuid"].as_str().unwrap_or_default())?
    };
    let target_node_uuid = if read_endpoints {
        match cols.get(2).and_then(redis_val_to_string) {
            Some(s) if !s.is_empty() => parse_uuid(&s)?,
            _ => parse_uuid(v["target_node_uuid"].as_str().unwrap_or_default())?,
        }
    } else {
        parse_uuid(v["target_node_uuid"].as_str().unwrap_or_default())?
    };
    Ok(EntityEdge {
        uuid: parse_uuid(v["uuid"].as_str().unwrap_or_default())?,
        group_id: v["group_id"].as_str().unwrap_or_default().to_string(),
        source_node_uuid,
        target_node_uuid,
        name: v["name"].as_str().unwrap_or_default().to_string(),
        fact: v["fact"].as_str().unwrap_or_default().to_string(),
        fact_embedding: serde_json::from_value(v["fact_embedding"].clone()).ok(),
        episodes: serde_json::from_value(v["episodes"].clone()).unwrap_or_default(),
        attributes: strip_reserved_edge_keys(v["attributes"].clone()),
        valid_at: parse_dt(v["valid_at"].as_str().unwrap_or_default())?,
        invalid_at: parse_opt_dt(v["invalid_at"].as_str().map(str::to_string))?,
        created_at: parse_dt(v["created_at"].as_str().unwrap_or_default())?,
        expired_at: parse_opt_dt(v["expired_at"].as_str().map(str::to_string))?,
    })
}

#[async_trait]
impl GraphDriver for FalkorDbDriver {
    fn capabilities(&self) -> DriverCapabilities {
        DriverCapabilities {
            driver_name: "falkordb".to_string(),
            supports_vector_search: true,
            supports_fulltext_search: true,
            supports_graph_traversal: true,
            // Separate GRAPH.QUERY calls for invalidation + upsert are not cross-command atomic.
            supports_transactions: false,
            supports_batch_writes: false,
            max_embedding_dims: Some(self.config.vector_dimensions),
        }
    }

    async fn health_check(&self) -> Result<(), CoreError> {
        let mut conn = self.conn.clone();
        let pong: String = redis::cmd("PING")
            .query_async(&mut conn)
            .await
            .map_err(|e| CoreError::Driver(format!("falkordb PING error: {e}")))?;
        if pong.eq_ignore_ascii_case("PONG") {
            Ok(())
        } else {
            Err(CoreError::Driver(format!(
                "unexpected FalkorDB PING response: {pong}"
            )))
        }
    }

    async fn save_episode(&self, episode: &EpisodicNode) -> Result<(), CoreError> {
        let payload = serde_json::to_string(&serde_json::json!({
            "uuid": episode.uuid,
            "group_id": episode.group_id,
            "name": episode.name,
            "source": source_to_str(episode.source),
            "source_description": episode.source_description,
            "content": episode.content,
            "valid_at": episode.valid_at.to_rfc3339(),
            "invalid_at": episode.invalid_at.map(|d| d.to_rfc3339()),
            "created_at": episode.created_at.to_rfc3339(),
            "expired_at": episode.expired_at.map(|d| d.to_rfc3339()),
            "entity_edges": episode.entity_edges,
        }))?;
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(episode.group_id)),
                ("uuid", serde_json::json!(episode.uuid.to_string())),
                ("valid_at", serde_json::json!(episode.valid_at.to_rfc3339())),
                ("payload", serde_json::json!(payload)),
            ],
            "MERGE (e:Episodic { group_id: $group_id, uuid: $uuid }) \
             SET e.valid_at = $valid_at, e.payload = $payload",
        )?;
        self.graph_query_for_group(&episode.group_id, &q).await?;
        Ok(())
    }

    async fn get_episode(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EpisodicNode>, CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("uuid", serde_json::json!(uuid.to_string())),
            ],
            "MATCH (e:Episodic { group_id: $group_id, uuid: $uuid }) RETURN e.payload",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        let rows = extract_rows(&resp);
        match rows.first() {
            Some(cols) => Ok(Some(row_to_episode(cols)?)),
            None => Ok(None),
        }
    }

    async fn list_episodes(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EpisodicNode>, CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("limit", serde_json::json!(limit)),
            ],
            "MATCH (e:Episodic { group_id: $group_id }) \
             RETURN e.payload ORDER BY e.valid_at DESC, e.uuid ASC LIMIT $limit",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        extract_rows(&resp)
            .iter()
            .map(|cols| row_to_episode(cols))
            .collect()
    }

    async fn save_entity(&self, entity: &EntityNode) -> Result<(), CoreError> {
        let payload = serde_json::to_string(entity)?;
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(entity.group_id)),
                ("uuid", serde_json::json!(entity.uuid.to_string())),
                ("name", serde_json::json!(entity.name)),
                ("name_lower", serde_json::json!(entity.name.to_lowercase())),
                ("summary", serde_json::json!(entity.summary)),
                ("payload", serde_json::json!(payload)),
            ],
            "MERGE (n:Entity { group_id: $group_id, uuid: $uuid }) \
             SET n.name = $name, n.name_lower = $name_lower, n.summary = $summary, n.payload = $payload",
        )?;
        self.graph_query_for_group(&entity.group_id, &q).await?;
        Ok(())
    }

    async fn get_entity(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityNode>, CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("uuid", serde_json::json!(uuid.to_string())),
            ],
            "MATCH (n:Entity { group_id: $group_id, uuid: $uuid }) RETURN n.payload",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        match extract_rows(&resp).first() {
            Some(cols) => Ok(Some(row_to_entity(cols)?)),
            None => Ok(None),
        }
    }

    async fn find_entity_by_name(
        &self,
        group_id: &str,
        name: &str,
    ) -> Result<Option<EntityNode>, CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("name_lower", serde_json::json!(name.to_lowercase())),
            ],
            "MATCH (n:Entity { group_id: $group_id, name_lower: $name_lower }) \
             RETURN n.payload LIMIT 1",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        match extract_rows(&resp).first() {
            Some(cols) => Ok(Some(row_to_entity(cols)?)),
            None => Ok(None),
        }
    }

    async fn save_episodic_edge(&self, edge: &EpisodicEdge) -> Result<(), CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(edge.group_id)),
                ("uuid", serde_json::json!(edge.uuid.to_string())),
                (
                    "source_uuid",
                    serde_json::json!(edge.source_node_uuid.to_string()),
                ),
                (
                    "target_uuid",
                    serde_json::json!(edge.target_node_uuid.to_string()),
                ),
                ("valid_at", serde_json::json!(edge.valid_at.to_rfc3339())),
            ],
            "MATCH (ep:Episodic { group_id: $group_id, uuid: $source_uuid }), \
                   (ent:Entity { group_id: $group_id, uuid: $target_uuid }) \
             MERGE (ep)-[r:MENTIONS { group_id: $group_id, uuid: $uuid }]->(ent) \
             SET r.valid_at = $valid_at",
        )?;
        self.graph_query_for_group(&edge.group_id, &q).await?;
        Ok(())
    }

    async fn save_entity_edge(&self, edge: &EntityEdge) -> Result<(), CoreError> {
        if let Some(emb) = &edge.fact_embedding {
            if emb.len() != self.config.vector_dimensions {
                return Err(CoreError::Driver(format!(
                    "falkordb vector dimension mismatch: expected {}, got {}",
                    self.config.vector_dimensions,
                    emb.len()
                )));
            }
            self.ensure_indexes_for_group(&edge.group_id).await?;
        }
        let payload = serde_json::to_string(edge)?;
        let mut params = vec![
            ("group_id", serde_json::json!(edge.group_id)),
            ("uuid", serde_json::json!(edge.uuid.to_string())),
            (
                "source_uuid",
                serde_json::json!(edge.source_node_uuid.to_string()),
            ),
            (
                "target_uuid",
                serde_json::json!(edge.target_node_uuid.to_string()),
            ),
            ("name", serde_json::json!(edge.name)),
            ("fact", serde_json::json!(edge.fact)),
            ("valid_at", serde_json::json!(edge.valid_at.to_rfc3339())),
            ("payload", serde_json::json!(payload)),
        ];
        let set_embedding = if let Some(emb) = &edge.fact_embedding {
            params.push(("fact_embedding", serde_json::json!(emb)));
            ", r.fact_embedding = vecf32($fact_embedding)"
        } else {
            ""
        };
        let q = format_cypher_with_params(
            &params,
            &format!(
                "MATCH (s:Entity {{ group_id: $group_id, uuid: $source_uuid }}), \
                       (t:Entity {{ group_id: $group_id, uuid: $target_uuid }}) \
                 MERGE (s)-[r:RELATES_TO {{ group_id: $group_id, uuid: $uuid }}]->(t) \
                 SET r.name = $name, r.fact = $fact, r.valid_at = $valid_at, r.payload = $payload{set_embedding}"
            ),
        )?;
        self.graph_query_for_group(&edge.group_id, &q).await?;
        Ok(())
    }

    async fn get_entity_edge(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityEdge>, CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("uuid", serde_json::json!(uuid.to_string())),
            ],
            "MATCH ()-[r:RELATES_TO { group_id: $group_id, uuid: $uuid }]->() RETURN r.payload",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        match extract_rows(&resp).first() {
            Some(cols) => Ok(Some(row_to_entity_edge(cols)?)),
            None => Ok(None),
        }
    }

    async fn get_entity_edges(
        &self,
        group_id: &str,
        node_uuid: Uuid,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("node_uuid", serde_json::json!(node_uuid.to_string())),
            ],
            "MATCH (s:Entity { group_id: $group_id })-[r:RELATES_TO { group_id: $group_id }]->(t:Entity { group_id: $group_id }) \
             WHERE s.uuid = $node_uuid OR t.uuid = $node_uuid \
             RETURN r.payload ORDER BY r.valid_at DESC",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        extract_rows(&resp)
            .iter()
            .map(|cols| row_to_entity_edge_with_endpoints(cols, true))
            .collect()
    }

    async fn find_edges_between(
        &self,
        group_id: &str,
        source_uuid: Uuid,
        target_uuid: Uuid,
        name: Option<&str>,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let mut params = vec![
            ("group_id", serde_json::json!(group_id)),
            ("source_uuid", serde_json::json!(source_uuid.to_string())),
            ("target_uuid", serde_json::json!(target_uuid.to_string())),
        ];
        let cypher = if let Some(n) = name {
            params.push(("name", serde_json::json!(n)));
            "MATCH (s:Entity { group_id: $group_id, uuid: $source_uuid })-[r:RELATES_TO { group_id: $group_id, name: $name }]->(t:Entity { group_id: $group_id, uuid: $target_uuid }) \
             RETURN r.payload ORDER BY r.valid_at ASC"
        } else {
            "MATCH (s:Entity { group_id: $group_id, uuid: $source_uuid })-[r:RELATES_TO { group_id: $group_id }]->(t:Entity { group_id: $group_id, uuid: $target_uuid }) \
             RETURN r.payload ORDER BY r.valid_at ASC"
        };
        let q = format_cypher_with_params(&params, cypher)?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        extract_rows(&resp)
            .iter()
            .map(|cols| row_to_entity_edge_with_endpoints(cols, true))
            .collect()
    }

    async fn invalidate_edge(
        &self,
        group_id: &str,
        edge_uuid: Uuid,
        invalid_at: DateTime<Utc>,
        expired_at: DateTime<Utc>,
    ) -> Result<(), CoreError> {
        let mut edge = self
            .get_entity_edge(group_id, edge_uuid)
            .await?
            .ok_or_else(|| CoreError::NotFound {
                kind: "entity_edge",
                group_id: group_id.to_string(),
                uuid: edge_uuid,
            })?;
        edge.invalid_at = Some(invalid_at);
        edge.expired_at = Some(expired_at);
        self.save_entity_edge(&edge).await
    }

    async fn search_edges_text(
        &self,
        group_id: &str,
        query_text: &str,
        limit: usize,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let q = if query_text.trim().is_empty() {
            format_cypher_with_params(
                &[
                    ("group_id", serde_json::json!(group_id)),
                    ("limit", serde_json::json!(limit)),
                ],
                "MATCH ()-[r:RELATES_TO { group_id: $group_id }]->() \
                 RETURN r.payload, startNode(r).uuid, endNode(r).uuid ORDER BY r.valid_at DESC LIMIT $limit",
            )?
        } else {
            format_cypher_with_params(
                &[
                    ("group_id", serde_json::json!(group_id)),
                    ("needle", serde_json::json!(query_text.to_lowercase())),
                    ("limit", serde_json::json!(limit)),
                ],
                "MATCH ()-[r:RELATES_TO { group_id: $group_id }]->() \
                 WHERE toLower(r.fact) CONTAINS $needle OR toLower(r.name) CONTAINS $needle \
                 RETURN r.payload, startNode(r).uuid, endNode(r).uuid ORDER BY r.valid_at DESC LIMIT $limit",
            )?
        };
        let resp = self.graph_query_for_group(group_id, &q).await?;
        extract_rows(&resp)
            .iter()
            .map(|cols| row_to_entity_edge_with_endpoints(cols, true))
            .collect()
    }

    async fn search_edges_vector(
        &self,
        group_id: &str,
        embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<(EntityEdge, f32)>, CoreError> {
        if embedding.len() != self.config.vector_dimensions {
            return Err(CoreError::Driver(format!(
                "falkordb vector dimension mismatch: expected {}, got {}",
                self.config.vector_dimensions,
                embedding.len()
            )));
        }
        self.ensure_indexes_for_group(group_id).await?;
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("limit", serde_json::json!(limit)),
                ("embedding", serde_json::json!(embedding)),
            ],
            "CALL db.idx.vector.queryRelationships('RELATES_TO', 'fact_embedding', $limit, vecf32($embedding)) \
             YIELD relationship, score \
             WHERE relationship.group_id = $group_id \
             RETURN relationship.payload, score",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        let mut out = Vec::new();
        for cols in extract_rows(&resp) {
            let edge = row_to_entity_edge(&cols)?;
            let distance = cols
                .get(1)
                .and_then(redis_val_to_string)
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.0);
            let similarity = (1.0 - distance).clamp(-1.0, 1.0);
            out.push((edge, similarity));
        }
        Ok(out)
    }

    async fn get_subgraph(
        &self,
        group_id: &str,
        center_uuid: Uuid,
        max_hops: usize,
        as_of: Option<DateTime<Utc>>,
    ) -> Result<Subgraph, CoreError> {
        if max_hops == 0 {
            let nodes = self
                .get_entity(group_id, center_uuid)
                .await?
                .into_iter()
                .collect();
            return Ok(Subgraph {
                group_id: group_id.to_string(),
                nodes,
                edges: Vec::new(),
                episodes: Vec::new(),
            });
        }
        let hops = max_hops.clamp(1, 8);
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("center_uuid", serde_json::json!(center_uuid.to_string())),
            ],
            &format!(
                "MATCH p = (c:Entity {{ group_id: $group_id, uuid: $center_uuid }})-[:RELATES_TO*1..{hops}]-(o:Entity {{ group_id: $group_id }}) \
                 UNWIND relationships(p) AS rel \
                 RETURN DISTINCT rel.payload"
            ),
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        let mut edges = Vec::new();
        let mut node_ids = BTreeSet::new();
        node_ids.insert(center_uuid);

        for cols in extract_rows(&resp) {
            let edge = row_to_entity_edge(&cols)?;
            if edge.matches_temporal(as_of, None, false) {
                node_ids.insert(edge.source_node_uuid);
                node_ids.insert(edge.target_node_uuid);
                edges.push(edge);
            }
        }

        let mut nodes_map = HashMap::new();
        for id in node_ids {
            if let Some(node) = self.get_entity(group_id, id).await? {
                nodes_map.insert(id, node);
            }
        }
        let mut nodes: Vec<EntityNode> = nodes_map.into_values().collect();
        nodes.sort_by_key(|n| n.uuid);

        Ok(Subgraph {
            group_id: group_id.to_string(),
            nodes,
            edges,
            episodes: Vec::new(),
        })
    }

    async fn list_entities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EntityNode>, CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("limit", serde_json::json!(limit)),
            ],
            "MATCH (n:Entity { group_id: $group_id }) RETURN n.payload ORDER BY n.uuid ASC LIMIT $limit",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        extract_rows(&resp)
            .iter()
            .map(|cols| row_to_entity(cols))
            .collect()
    }

    async fn delete_episode(&self, group_id: &str, uuid: Uuid) -> Result<bool, CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("uuid", serde_json::json!(uuid.to_string())),
            ],
            "MATCH (e:Episodic { group_id: $group_id, uuid: $uuid }) WITH e, count(e) AS cnt DETACH DELETE e RETURN cnt",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        Ok(!extract_rows(&resp).is_empty())
    }

    async fn delete_entity_edges_by_type(
        &self,
        group_id: &str,
        edge_name: &str,
    ) -> Result<usize, CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("edge_name", serde_json::json!(edge_name)),
            ],
            "MATCH ()-[r:RELATES_TO { group_id: $group_id, name: $edge_name }]->() WITH r DELETE r RETURN count(r)",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        let count = extract_rows(&resp)
            .first()
            .and_then(|cols| cols.first())
            .and_then(redis_val_to_string)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        Ok(count)
    }

    async fn delete_group(&self, group_id: &str) -> Result<(), CoreError> {
        self.delete_group_graph(group_id).await
    }

    async fn save_community(&self, community: &CommunityNode) -> Result<(), CoreError> {
        let payload = serde_json::to_string(community)?;
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(community.group_id)),
                ("uuid", serde_json::json!(community.uuid.to_string())),
                (
                    "created_at",
                    serde_json::json!(community.created_at.to_rfc3339()),
                ),
                ("payload", serde_json::json!(payload)),
            ],
            "MERGE (c:Community { group_id: $group_id, uuid: $uuid }) \
             SET c.created_at = $created_at, c.payload = $payload",
        )?;
        self.graph_query_for_group(&community.group_id, &q).await?;
        Ok(())
    }

    async fn list_communities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<CommunityNode>, CoreError> {
        let q = format_cypher_with_params(
            &[
                ("group_id", serde_json::json!(group_id)),
                ("limit", serde_json::json!(limit)),
            ],
            "MATCH (c:Community { group_id: $group_id }) RETURN c.payload ORDER BY c.created_at DESC, c.uuid ASC LIMIT $limit",
        )?;
        let resp = self.graph_query_for_group(group_id, &q).await?;
        extract_rows(&resp)
            .iter()
            .map(|cols| {
                let raw = cols.first().and_then(redis_val_to_string).ok_or_else(|| {
                    CoreError::Driver("missing FalkorDB community payload".to_string())
                })?;
                Ok(serde_json::from_str::<CommunityNode>(&raw)?)
            })
            .collect()
    }
}

/// Builds a Cypher `OR` temporal filter with unique, indexed parameter names per branch
/// so later branches never overwrite earlier parameter bindings.
pub fn build_disjoint_temporal_or_cypher(
    alias: &str,
    windows: &[(DateTime<Utc>, DateTime<Utc>)],
) -> (String, Vec<(String, serde_json::Value)>) {
    if windows.is_empty() {
        return ("true".to_string(), Vec::new());
    }
    let mut clauses = Vec::with_capacity(windows.len());
    let mut params = Vec::with_capacity(windows.len() * 2);
    for (idx, (start, end)) in windows.iter().enumerate() {
        let s_key = format!("win_start_{idx}");
        let e_key = format!("win_end_{idx}");
        clauses.push(format!(
            "({alias}.valid_at <= ${s_key} AND ({alias}.invalid_at = '' OR ${e_key} < {alias}.invalid_at))"
        ));
        params.push((s_key, serde_json::json!(start.to_rfc3339())));
        params.push((e_key, serde_json::json!(end.to_rfc3339())));
    }
    (format!("({})", clauses.join(" OR ")), params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cypher_param_formatting_escapes_strings() {
        let q = format_cypher_with_params(
            &[("group_id", serde_json::json!("a\"b"))],
            "MATCH (n { group_id: $group_id }) RETURN n",
        )
        .unwrap();
        assert!(q.starts_with(r#"CYPHER group_id="a\"b" MATCH"#));

        let underscore = format_cypher_with_params(
            &[("needle", serde_json::json!("_"))],
            "WHERE toLower(r.fact) CONTAINS $needle",
        )
        .unwrap();
        assert!(underscore.contains(r#"needle="_""#));
    }

    #[test]
    fn strips_reserved_keys_from_edge_attributes() {
        let cleaned = strip_reserved_edge_keys(serde_json::json!({
            "group_id": "leak",
            "source_node_uuid": "leak",
            "custom": "kept"
        }));
        assert_eq!(cleaned, serde_json::json!({"custom": "kept"}));
    }

    #[test]
    fn disjoint_temporal_or_clauses_use_unique_param_names() {
        use chrono::TimeZone;
        let w0 = (
            Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap(),
            Utc.with_ymd_and_hms(2024, 2, 1, 0, 0, 0).unwrap(),
        );
        let w1 = (
            Utc.with_ymd_and_hms(2024, 6, 1, 0, 0, 0).unwrap(),
            Utc.with_ymd_and_hms(2024, 7, 1, 0, 0, 0).unwrap(),
        );
        let (clause, params) = build_disjoint_temporal_or_cypher("r", &[w0, w1]);
        assert!(clause.contains("$win_start_0"));
        assert!(clause.contains("$win_end_0"));
        assert!(clause.contains("$win_start_1"));
        assert!(clause.contains("$win_end_1"));
        let keys: std::collections::HashSet<&str> =
            params.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys.len(), 4);
    }

    #[test]
    fn index_statements_include_group_uuid_and_fulltext() {
        let stmts = FalkorDbDriver::index_statements_for_dims(768);
        assert_eq!(stmts.len(), 5);
        assert!(stmts.iter().any(|s| s.contains("ON (e.group_id, e.uuid)")));
        assert!(stmts.iter().any(|s| s.contains("CREATE FULLTEXT INDEX")));
        assert!(
            stmts
                .iter()
                .any(|s| s.contains("CREATE VECTOR INDEX") && s.contains("dimension: 768"))
        );
    }
}

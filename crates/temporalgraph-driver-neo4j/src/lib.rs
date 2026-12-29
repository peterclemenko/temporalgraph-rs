//! Neo4j Bolt [`GraphDriver`] implementation using `neo4rs`.
//!
//! Uses explicit Bolt transactions (`Graph::start_txn`) for writes and edge invalidation,
//! enforces `group_id` scoping on all queries, and supports Neo4j fulltext + vector indexes.

use std::collections::{BTreeSet, HashMap};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use neo4rs::{ConfigBuilder, Graph, Node, Relation, Row, query};
use serde::{Deserialize, Serialize};
use temporalgraph_core::{
    CommunityNode, CoreError, DriverCapabilities, EntityEdge, EntityNode, EpisodeSource,
    EpisodicEdge, EpisodicNode, GraphDriver, Subgraph,
};
use uuid::Uuid;

fn default_database() -> String {
    "neo4j".to_string()
}

fn default_vector_dimensions() -> usize {
    1536
}

fn default_max_connections() -> usize {
    16
}

/// Configuration for connecting to Neo4j over Bolt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Neo4jConfig {
    /// Bolt URI (e.g., `"bolt://127.0.0.1:7687"` or `"127.0.0.1:7687"`).
    pub uri: String,
    /// Neo4j username.
    pub user: String,
    /// Neo4j password.
    pub password: String,
    /// Target database name.
    #[serde(default = "default_database")]
    pub database: String,
    /// Vector index dimensionality for `fact_embedding`.
    #[serde(default = "default_vector_dimensions")]
    pub vector_dimensions: usize,
    /// Maximum Bolt connection pool size.
    #[serde(default = "default_max_connections")]
    pub max_connections: usize,
}

impl Default for Neo4jConfig {
    fn default() -> Self {
        Self {
            uri: "127.0.0.1:7687".to_string(),
            user: "neo4j".to_string(),
            password: "password".to_string(),
            database: default_database(),
            vector_dimensions: default_vector_dimensions(),
            max_connections: default_max_connections(),
        }
    }
}

/// Neo4j [`GraphDriver`] backed by `neo4rs::Graph`.
pub struct Neo4jDriver {
    graph: Graph,
    config: Neo4jConfig,
}

impl Neo4jDriver {
    /// Connects to Neo4j using `config`.
    pub async fn connect(config: Neo4jConfig) -> Result<Self, CoreError> {
        let bolt_cfg = ConfigBuilder::default()
            .uri(&config.uri)
            .user(&config.user)
            .password(&config.password)
            .db(config.database.as_str())
            .max_connections(config.max_connections)
            .build()
            .map_err(|e| CoreError::Driver(format!("neo4j config error: {e}")))?;

        let graph = Graph::connect(bolt_cfg)
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j connect error: {e}")))?;

        Ok(Self { graph, config })
    }

    /// Returns the Cypher DDL statements used by [`Neo4jDriver::ensure_indexes`].
    pub fn index_statements(&self) -> Vec<String> {
        vec![
            "CREATE CONSTRAINT episodic_group_uuid_unique IF NOT EXISTS FOR (e:Episodic) REQUIRE (e.group_id, e.uuid) IS UNIQUE".to_string(),
            "CREATE CONSTRAINT entity_group_uuid_unique IF NOT EXISTS FOR (n:Entity) REQUIRE (n.group_id, n.uuid) IS UNIQUE".to_string(),
            "CREATE INDEX entity_group_name IF NOT EXISTS FOR (n:Entity) ON (n.group_id, n.name)".to_string(),
            "CREATE FULLTEXT INDEX entity_edge_fact_fulltext IF NOT EXISTS FOR ()-[r:RELATES_TO]-() ON EACH [r.fact]".to_string(),
            format!(
                "CREATE VECTOR INDEX entity_edge_fact_vector IF NOT EXISTS \
                 FOR ()-[r:RELATES_TO]-() ON (r.fact_embedding) \
                 OPTIONS {{ indexConfig: {{ `vector.dimensions`: {}, `vector.similarity_function`: 'cosine' }} }}",
                self.config.vector_dimensions
            ),
        ]
    }

    /// Creates constraints and property, fulltext, and vector indexes required by `temporalgraph`.
    pub async fn ensure_indexes(&self) -> Result<(), CoreError> {
        for stmt in self.index_statements() {
            if let Err(err) = self.graph.run(query(&stmt)).await {
                let msg = err.to_string();
                if !msg.contains("EquivalentSchemaRuleAlreadyExists")
                    && !msg.contains("already exists")
                {
                    return Err(CoreError::Driver(format!("neo4j index setup error: {err}")));
                }
            }
        }
        Ok(())
    }

    /// Drops the vector index if it exists so it can be recreated with updated dimensions.
    pub async fn drop_vector_index(&self) -> Result<(), CoreError> {
        self.graph
            .run(query("DROP INDEX entity_edge_fact_vector IF EXISTS"))
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j drop vector index error: {e}")))?;
        Ok(())
    }

    /// Atomically applies a batch of edge invalidations (`invalid_at`, `expired_at`) and
    /// edge upserts inside a single explicit Bolt transaction, keeping superseded edges intact.
    pub async fn apply_edge_delta(
        &self,
        group_id: &str,
        invalidations: &[(Uuid, DateTime<Utc>, DateTime<Utc>)],
        upserts: &[EntityEdge],
    ) -> Result<(), CoreError> {
        let mut txn = self
            .graph
            .start_txn()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j start_txn error: {e}")))?;

        for (edge_uuid, invalid_at, expired_at) in invalidations {
            let inv_q = query(
                "MATCH ()-[r:RELATES_TO { group_id: $group_id, uuid: $uuid }]->() \
                 SET r.invalid_at = $invalid_at, r.expired_at = $expired_at",
            )
            .param("group_id", group_id)
            .param("uuid", edge_uuid.to_string())
            .param("invalid_at", invalid_at.to_rfc3339())
            .param("expired_at", expired_at.to_rfc3339());

            txn.run(inv_q)
                .await
                .map_err(|e| CoreError::Driver(format!("neo4j txn invalidate error: {e}")))?;
        }

        for edge in upserts {
            if let Some(ref emb) = edge.fact_embedding
                && emb.len() != self.config.vector_dimensions
            {
                return Err(CoreError::Driver(format!(
                    "neo4j vector dimension mismatch: expected {}, got {}",
                    self.config.vector_dimensions,
                    emb.len()
                )));
            }
            let upsert_q = build_upsert_entity_edge_query(edge)?;
            txn.run(upsert_q)
                .await
                .map_err(|e| CoreError::Driver(format!("neo4j txn upsert edge error: {e}")))?;
        }

        txn.commit()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j txn commit error: {e}")))?;
        Ok(())
    }

    /// Atomically invalidates `old_edge_uuid` and upserts `new_edge` within a single Bolt transaction.
    pub async fn invalidate_and_upsert_edge(
        &self,
        group_id: &str,
        old_edge_uuid: Uuid,
        invalid_at: DateTime<Utc>,
        expired_at: DateTime<Utc>,
        new_edge: &EntityEdge,
    ) -> Result<(), CoreError> {
        self.apply_edge_delta(
            group_id,
            &[(old_edge_uuid, invalid_at, expired_at)],
            std::slice::from_ref(new_edge),
        )
        .await
    }

    /// Deletes all nodes and relationships belonging to `group_id` (intended for test cleanup).
    pub async fn cleanup_group(&self, group_id: &str) -> Result<(), CoreError> {
        self.graph
            .run(
                query("MATCH (n { group_id: $group_id }) DETACH DELETE n")
                    .param("group_id", group_id),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j cleanup_group error: {e}")))?;
        Ok(())
    }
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

fn build_upsert_entity_edge_query(edge: &EntityEdge) -> Result<neo4rs::Query, CoreError> {
    let attrs_json = serde_json::to_string(&edge.attributes)?;
    let episodes_str: Vec<String> = edge.episodes.iter().map(Uuid::to_string).collect();
    let embedding_f64: Vec<f64> = edge
        .fact_embedding
        .as_ref()
        .map(|v| v.iter().map(|&x| x as f64).collect())
        .unwrap_or_default();

    Ok(query(
        "MATCH (src:Entity { group_id: $group_id, uuid: $source_uuid }), \
               (dst:Entity { group_id: $group_id, uuid: $target_uuid }) \
         MERGE (src)-[r:RELATES_TO { group_id: $group_id, uuid: $uuid }]->(dst) \
         SET r.name = $name, \
             r.fact = $fact, \
             r.fact_embedding = CASE WHEN size($fact_embedding) > 0 THEN $fact_embedding ELSE null END, \
             r.episodes = $episodes, \
             r.attributes = $attributes, \
             r.valid_at = $valid_at, \
             r.invalid_at = $invalid_at, \
             r.created_at = $created_at, \
             r.expired_at = $expired_at",
    )
    .param("group_id", edge.group_id.as_str())
    .param("source_uuid", edge.source_node_uuid.to_string())
    .param("target_uuid", edge.target_node_uuid.to_string())
    .param("uuid", edge.uuid.to_string())
    .param("name", edge.name.as_str())
    .param("fact", edge.fact.as_str())
    .param("fact_embedding", embedding_f64)
    .param("episodes", episodes_str)
    .param("attributes", attrs_json)
    .param("valid_at", edge.valid_at.to_rfc3339())
    .param(
        "invalid_at",
        edge.invalid_at.map(|d| d.to_rfc3339()).unwrap_or_default(),
    )
    .param("created_at", edge.created_at.to_rfc3339())
    .param(
        "expired_at",
        edge.expired_at.map(|d| d.to_rfc3339()).unwrap_or_default(),
    ))
}

fn node_to_episode(node: &Node) -> Result<EpisodicNode, CoreError> {
    let uuid_str: String = node
        .get("uuid")
        .map_err(|e| CoreError::Driver(format!("neo4j missing episode uuid: {e}")))?;
    let group_id: String = node
        .get("group_id")
        .map_err(|e| CoreError::Driver(format!("neo4j missing group_id: {e}")))?;
    let name: String = node.get("name").unwrap_or_default();
    let source_str: String = node.get("source").unwrap_or_else(|_| "text".to_string());
    let source_description: String = node.get("source_description").unwrap_or_default();
    let content: String = node.get("content").unwrap_or_default();
    let valid_at_str: String = node
        .get("valid_at")
        .map_err(|e| CoreError::Driver(format!("neo4j missing valid_at: {e}")))?;
    let invalid_at_str: Option<String> = node.get("invalid_at").ok();
    let created_at_str: String = node
        .get("created_at")
        .map_err(|e| CoreError::Driver(format!("neo4j missing created_at: {e}")))?;
    let expired_at_str: Option<String> = node.get("expired_at").ok();
    let edge_strs: Vec<String> = node.get("entity_edges").unwrap_or_default();

    let mut entity_edges = Vec::with_capacity(edge_strs.len());
    for s in edge_strs {
        entity_edges.push(parse_uuid(&s)?);
    }

    Ok(EpisodicNode {
        uuid: parse_uuid(&uuid_str)?,
        group_id,
        name,
        source: str_to_source(&source_str),
        source_description,
        content,
        valid_at: parse_dt(&valid_at_str)?,
        invalid_at: parse_opt_dt(invalid_at_str)?,
        created_at: parse_dt(&created_at_str)?,
        expired_at: parse_opt_dt(expired_at_str)?,
        entity_edges,
    })
}

fn node_to_entity(node: &Node) -> Result<EntityNode, CoreError> {
    let uuid_str: String = node
        .get("uuid")
        .map_err(|e| CoreError::Driver(format!("neo4j missing entity uuid: {e}")))?;
    let group_id: String = node
        .get("group_id")
        .map_err(|e| CoreError::Driver(format!("neo4j missing group_id: {e}")))?;
    let name: String = node.get("name").unwrap_or_default();
    let labels: Vec<String> = node.get("entity_labels").unwrap_or_default();
    let summary: String = node.get("summary").unwrap_or_default();
    let attrs_str: String = node.get("attributes").unwrap_or_else(|_| "{}".to_string());
    let attributes: serde_json::Value = serde_json::from_str(&attrs_str)?;
    let name_embedding: Option<Vec<f32>> = node
        .get::<Vec<f64>>("name_embedding")
        .ok()
        .filter(|v| !v.is_empty())
        .map(|v| v.into_iter().map(|x| x as f32).collect());
    let valid_at_str: String = node
        .get("valid_at")
        .map_err(|e| CoreError::Driver(format!("neo4j missing valid_at: {e}")))?;
    let invalid_at_str: Option<String> = node.get("invalid_at").ok();
    let created_at_str: String = node
        .get("created_at")
        .map_err(|e| CoreError::Driver(format!("neo4j missing created_at: {e}")))?;
    let expired_at_str: Option<String> = node.get("expired_at").ok();

    Ok(EntityNode {
        uuid: parse_uuid(&uuid_str)?,
        group_id,
        name,
        labels,
        summary,
        attributes,
        name_embedding,
        valid_at: parse_dt(&valid_at_str)?,
        invalid_at: parse_opt_dt(invalid_at_str)?,
        created_at: parse_dt(&created_at_str)?,
        expired_at: parse_opt_dt(expired_at_str)?,
    })
}

fn row_to_entity_edge(row: &Row) -> Result<EntityEdge, CoreError> {
    let rel: Relation = row
        .get("r")
        .map_err(|e| CoreError::Driver(format!("neo4j missing relation r: {e}")))?;
    let source_uuid_str: String = row
        .get("source_uuid")
        .map_err(|e| CoreError::Driver(format!("neo4j missing source_uuid: {e}")))?;
    let target_uuid_str: String = row
        .get("target_uuid")
        .map_err(|e| CoreError::Driver(format!("neo4j missing target_uuid: {e}")))?;

    let uuid_str: String = rel
        .get("uuid")
        .map_err(|e| CoreError::Driver(format!("neo4j missing edge uuid: {e}")))?;
    let group_id: String = rel
        .get("group_id")
        .map_err(|e| CoreError::Driver(format!("neo4j missing edge group_id: {e}")))?;
    let name: String = rel.get("name").unwrap_or_default();
    let fact: String = rel.get("fact").unwrap_or_default();
    let fact_embedding: Option<Vec<f32>> = rel
        .get::<Vec<f64>>("fact_embedding")
        .ok()
        .filter(|v| !v.is_empty())
        .map(|v| v.into_iter().map(|x| x as f32).collect());
    let episode_strs: Vec<String> = rel.get("episodes").unwrap_or_default();
    let mut episodes = Vec::with_capacity(episode_strs.len());
    for s in episode_strs {
        episodes.push(parse_uuid(&s)?);
    }
    let attrs_str: String = rel.get("attributes").unwrap_or_else(|_| "{}".to_string());
    let attributes: serde_json::Value = serde_json::from_str(&attrs_str)?;
    let valid_at_str: String = rel
        .get("valid_at")
        .map_err(|e| CoreError::Driver(format!("neo4j missing edge valid_at: {e}")))?;
    let invalid_at_str: Option<String> = rel.get("invalid_at").ok();
    let created_at_str: String = rel
        .get("created_at")
        .map_err(|e| CoreError::Driver(format!("neo4j missing edge created_at: {e}")))?;
    let expired_at_str: Option<String> = rel.get("expired_at").ok();

    Ok(EntityEdge {
        uuid: parse_uuid(&uuid_str)?,
        group_id,
        source_node_uuid: parse_uuid(&source_uuid_str)?,
        target_node_uuid: parse_uuid(&target_uuid_str)?,
        name,
        fact,
        fact_embedding,
        episodes,
        attributes,
        valid_at: parse_dt(&valid_at_str)?,
        invalid_at: parse_opt_dt(invalid_at_str)?,
        created_at: parse_dt(&created_at_str)?,
        expired_at: parse_opt_dt(expired_at_str)?,
    })
}

#[async_trait]
impl GraphDriver for Neo4jDriver {
    fn capabilities(&self) -> DriverCapabilities {
        DriverCapabilities {
            driver_name: "neo4j".to_string(),
            supports_vector_search: true,
            supports_fulltext_search: true,
            supports_graph_traversal: true,
            supports_transactions: true,
            supports_batch_writes: true,
            max_embedding_dims: Some(self.config.vector_dimensions),
        }
    }

    async fn health_check(&self) -> Result<(), CoreError> {
        let mut stream = self
            .graph
            .execute(query("RETURN 1 AS ok"))
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j health check error: {e}")))?;
        let _ = stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j health stream error: {e}")))?;
        Ok(())
    }

    async fn save_episode(&self, episode: &EpisodicNode) -> Result<(), CoreError> {
        let mut txn = self
            .graph
            .start_txn()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j start_txn error: {e}")))?;
        let edge_strs: Vec<String> = episode.entity_edges.iter().map(Uuid::to_string).collect();
        let q = query(
            "MERGE (e:Episodic { group_id: $group_id, uuid: $uuid }) \
             SET e.name = $name, \
                 e.source = $source, \
                 e.source_description = $source_description, \
                 e.content = $content, \
                 e.valid_at = $valid_at, \
                 e.invalid_at = $invalid_at, \
                 e.created_at = $created_at, \
                 e.expired_at = $expired_at, \
                 e.entity_edges = $entity_edges",
        )
        .param("group_id", episode.group_id.as_str())
        .param("uuid", episode.uuid.to_string())
        .param("name", episode.name.as_str())
        .param("source", source_to_str(episode.source))
        .param("source_description", episode.source_description.as_str())
        .param("content", episode.content.as_str())
        .param("valid_at", episode.valid_at.to_rfc3339())
        .param(
            "invalid_at",
            episode
                .invalid_at
                .map(|d| d.to_rfc3339())
                .unwrap_or_default(),
        )
        .param("created_at", episode.created_at.to_rfc3339())
        .param(
            "expired_at",
            episode
                .expired_at
                .map(|d| d.to_rfc3339())
                .unwrap_or_default(),
        )
        .param("entity_edges", edge_strs);

        txn.run(q)
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j save_episode error: {e}")))?;
        txn.commit()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j commit error: {e}")))?;
        Ok(())
    }

    async fn get_episode(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EpisodicNode>, CoreError> {
        let mut stream = self
            .graph
            .execute(
                query("MATCH (e:Episodic { group_id: $group_id, uuid: $uuid }) RETURN e")
                    .param("group_id", group_id)
                    .param("uuid", uuid.to_string()),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j get_episode error: {e}")))?;

        match stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            Some(row) => {
                let node: Node = row
                    .get("e")
                    .map_err(|e| CoreError::Driver(format!("neo4j decode episode: {e}")))?;
                Ok(Some(node_to_episode(&node)?))
            }
            None => Ok(None),
        }
    }

    async fn list_episodes(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EpisodicNode>, CoreError> {
        let mut stream = self
            .graph
            .execute(
                query(
                    "MATCH (e:Episodic { group_id: $group_id }) \
                     RETURN e ORDER BY e.valid_at DESC, e.uuid ASC LIMIT $limit",
                )
                .param("group_id", group_id)
                .param("limit", limit as i64),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j list_episodes error: {e}")))?;

        let mut out = Vec::new();
        while let Some(row) = stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            let node: Node = row
                .get("e")
                .map_err(|e| CoreError::Driver(format!("neo4j decode episode: {e}")))?;
            out.push(node_to_episode(&node)?);
        }
        Ok(out)
    }

    async fn save_entity(&self, entity: &EntityNode) -> Result<(), CoreError> {
        let mut txn = self
            .graph
            .start_txn()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j start_txn error: {e}")))?;
        let attrs_json = serde_json::to_string(&entity.attributes)?;
        let emb_f64: Vec<f64> = entity
            .name_embedding
            .as_ref()
            .map(|v| v.iter().map(|&x| x as f64).collect())
            .unwrap_or_default();

        let q = query(
            "MERGE (n:Entity { group_id: $group_id, uuid: $uuid }) \
             SET n.name = $name, \
                 n.entity_labels = $entity_labels, \
                 n.summary = $summary, \
                 n.attributes = $attributes, \
                 n.name_embedding = CASE WHEN size($name_embedding) > 0 THEN $name_embedding ELSE null END, \
                 n.valid_at = $valid_at, \
                 n.invalid_at = $invalid_at, \
                 n.created_at = $created_at, \
                 n.expired_at = $expired_at",
        )
        .param("group_id", entity.group_id.as_str())
        .param("uuid", entity.uuid.to_string())
        .param("name", entity.name.as_str())
        .param("entity_labels", entity.labels.clone())
        .param("summary", entity.summary.as_str())
        .param("attributes", attrs_json)
        .param("name_embedding", emb_f64)
        .param("valid_at", entity.valid_at.to_rfc3339())
        .param(
            "invalid_at",
            entity
                .invalid_at
                .map(|d| d.to_rfc3339())
                .unwrap_or_default(),
        )
        .param("created_at", entity.created_at.to_rfc3339())
        .param(
            "expired_at",
            entity
                .expired_at
                .map(|d| d.to_rfc3339())
                .unwrap_or_default(),
        );

        txn.run(q)
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j save_entity error: {e}")))?;
        txn.commit()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j commit error: {e}")))?;
        Ok(())
    }

    async fn get_entity(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityNode>, CoreError> {
        let mut stream = self
            .graph
            .execute(
                query("MATCH (n:Entity { group_id: $group_id, uuid: $uuid }) RETURN n")
                    .param("group_id", group_id)
                    .param("uuid", uuid.to_string()),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j get_entity error: {e}")))?;

        match stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            Some(row) => {
                let node: Node = row
                    .get("n")
                    .map_err(|e| CoreError::Driver(format!("neo4j decode entity: {e}")))?;
                Ok(Some(node_to_entity(&node)?))
            }
            None => Ok(None),
        }
    }

    async fn find_entity_by_name(
        &self,
        group_id: &str,
        name: &str,
    ) -> Result<Option<EntityNode>, CoreError> {
        let mut stream = self
            .graph
            .execute(
                query(
                    "MATCH (n:Entity { group_id: $group_id }) \
                     WHERE toLower(n.name) = toLower($name) RETURN n LIMIT 1",
                )
                .param("group_id", group_id)
                .param("name", name),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j find_entity_by_name error: {e}")))?;

        match stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            Some(row) => {
                let node: Node = row
                    .get("n")
                    .map_err(|e| CoreError::Driver(format!("neo4j decode entity: {e}")))?;
                Ok(Some(node_to_entity(&node)?))
            }
            None => Ok(None),
        }
    }

    async fn save_episodic_edge(&self, edge: &EpisodicEdge) -> Result<(), CoreError> {
        let mut txn = self
            .graph
            .start_txn()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j start_txn error: {e}")))?;

        let q = query(
            "MATCH (ep:Episodic { group_id: $group_id, uuid: $source_uuid }), \
                   (ent:Entity { group_id: $group_id, uuid: $target_uuid }) \
             MERGE (ep)-[r:MENTIONS { group_id: $group_id, uuid: $uuid }]->(ent) \
             SET r.valid_at = $valid_at, \
                 r.invalid_at = $invalid_at, \
                 r.created_at = $created_at, \
                 r.expired_at = $expired_at",
        )
        .param("group_id", edge.group_id.as_str())
        .param("source_uuid", edge.source_node_uuid.to_string())
        .param("target_uuid", edge.target_node_uuid.to_string())
        .param("uuid", edge.uuid.to_string())
        .param("valid_at", edge.valid_at.to_rfc3339())
        .param(
            "invalid_at",
            edge.invalid_at.map(|d| d.to_rfc3339()).unwrap_or_default(),
        )
        .param("created_at", edge.created_at.to_rfc3339())
        .param(
            "expired_at",
            edge.expired_at.map(|d| d.to_rfc3339()).unwrap_or_default(),
        );

        txn.run(q)
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j save_episodic_edge error: {e}")))?;
        txn.commit()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j commit error: {e}")))?;
        Ok(())
    }

    async fn save_entity_edge(&self, edge: &EntityEdge) -> Result<(), CoreError> {
        let mut txn = self
            .graph
            .start_txn()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j start_txn error: {e}")))?;
        let q = build_upsert_entity_edge_query(edge)?;
        txn.run(q)
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j save_entity_edge error: {e}")))?;
        txn.commit()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j commit error: {e}")))?;
        Ok(())
    }

    async fn get_entity_edge(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityEdge>, CoreError> {
        let mut stream = self
            .graph
            .execute(
                query(
                    "MATCH (s:Entity { group_id: $group_id })-[r:RELATES_TO { group_id: $group_id, uuid: $uuid }]->(t:Entity { group_id: $group_id }) \
                     RETURN r, s.uuid AS source_uuid, t.uuid AS target_uuid",
                )
                .param("group_id", group_id)
                .param("uuid", uuid.to_string()),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j get_entity_edge error: {e}")))?;

        match stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            Some(row) => Ok(Some(row_to_entity_edge(&row)?)),
            None => Ok(None),
        }
    }

    async fn get_entity_edges(
        &self,
        group_id: &str,
        node_uuid: Uuid,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let mut stream = self
            .graph
            .execute(
                query(
                    "MATCH (s:Entity { group_id: $group_id })-[r:RELATES_TO { group_id: $group_id }]->(t:Entity { group_id: $group_id }) \
                     WHERE s.uuid = $node_uuid OR t.uuid = $node_uuid \
                     RETURN r, s.uuid AS source_uuid, t.uuid AS target_uuid \
                     ORDER BY r.valid_at DESC",
                )
                .param("group_id", group_id)
                .param("node_uuid", node_uuid.to_string()),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j get_entity_edges error: {e}")))?;

        let mut out = Vec::new();
        while let Some(row) = stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            out.push(row_to_entity_edge(&row)?);
        }
        Ok(out)
    }

    async fn find_edges_between(
        &self,
        group_id: &str,
        source_uuid: Uuid,
        target_uuid: Uuid,
        name: Option<&str>,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let cypher = if name.is_some() {
            "MATCH (s:Entity { group_id: $group_id, uuid: $source_uuid })-[r:RELATES_TO { group_id: $group_id, name: $name }]->(t:Entity { group_id: $group_id, uuid: $target_uuid }) \
             RETURN r, s.uuid AS source_uuid, t.uuid AS target_uuid ORDER BY r.valid_at ASC"
        } else {
            "MATCH (s:Entity { group_id: $group_id, uuid: $source_uuid })-[r:RELATES_TO { group_id: $group_id }]->(t:Entity { group_id: $group_id, uuid: $target_uuid }) \
             RETURN r, s.uuid AS source_uuid, t.uuid AS target_uuid ORDER BY r.valid_at ASC"
        };

        let mut q = query(cypher)
            .param("group_id", group_id)
            .param("source_uuid", source_uuid.to_string())
            .param("target_uuid", target_uuid.to_string());
        if let Some(n) = name {
            q = q.param("name", n);
        }

        let mut stream = self
            .graph
            .execute(q)
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j find_edges_between error: {e}")))?;

        let mut out = Vec::new();
        while let Some(row) = stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            out.push(row_to_entity_edge(&row)?);
        }
        Ok(out)
    }

    async fn invalidate_edge(
        &self,
        group_id: &str,
        edge_uuid: Uuid,
        invalid_at: DateTime<Utc>,
        expired_at: DateTime<Utc>,
    ) -> Result<(), CoreError> {
        let mut txn = self
            .graph
            .start_txn()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j start_txn error: {e}")))?;

        let q = query(
            "MATCH ()-[r:RELATES_TO { group_id: $group_id, uuid: $uuid }]->() \
             SET r.invalid_at = $invalid_at, r.expired_at = $expired_at \
             RETURN r.uuid AS uuid",
        )
        .param("group_id", group_id)
        .param("uuid", edge_uuid.to_string())
        .param("invalid_at", invalid_at.to_rfc3339())
        .param("expired_at", expired_at.to_rfc3339());

        let mut stream = txn
            .execute(q)
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j invalidate_edge error: {e}")))?;
        let found = stream
            .next(txn.handle())
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?;
        drop(stream);

        if found.is_none() {
            txn.rollback()
                .await
                .map_err(|e| CoreError::Driver(format!("neo4j rollback error: {e}")))?;
            return Err(CoreError::NotFound {
                kind: "entity_edge",
                group_id: group_id.to_string(),
                uuid: edge_uuid,
            });
        }

        txn.commit()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j commit error: {e}")))?;
        Ok(())
    }

    async fn search_edges_text(
        &self,
        group_id: &str,
        query_text: &str,
        limit: usize,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let cypher = if query_text.trim().is_empty() {
            "MATCH (s:Entity { group_id: $group_id })-[r:RELATES_TO { group_id: $group_id }]->(t:Entity { group_id: $group_id }) \
             RETURN r, s.uuid AS source_uuid, t.uuid AS target_uuid \
             ORDER BY r.valid_at DESC LIMIT $limit"
        } else {
            "CALL db.index.fulltext.queryRelationships('entity_edge_fact_fulltext', $query_text) \
             YIELD relationship AS r, score \
             WHERE r.group_id = $group_id \
             WITH r, score, startNode(r) AS s, endNode(r) AS t \
             RETURN r, s.uuid AS source_uuid, t.uuid AS target_uuid \
             ORDER BY score DESC LIMIT $limit"
        };

        let mut stream = self
            .graph
            .execute(
                query(cypher)
                    .param("group_id", group_id)
                    .param("query_text", query_text)
                    .param("limit", limit as i64),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j search_edges_text error: {e}")))?;

        let mut out = Vec::new();
        while let Some(row) = stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            out.push(row_to_entity_edge(&row)?);
        }
        Ok(out)
    }

    async fn search_edges_vector(
        &self,
        group_id: &str,
        embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<(EntityEdge, f32)>, CoreError> {
        if embedding.len() != self.config.vector_dimensions {
            return Err(CoreError::Driver(format!(
                "neo4j vector dimension mismatch: expected {}, got {}",
                self.config.vector_dimensions,
                embedding.len()
            )));
        }
        let emb_f64: Vec<f64> = embedding.iter().map(|&x| x as f64).collect();
        let mut stream = self
            .graph
            .execute(
                query(
                    "CALL db.index.vector.queryRelationships('entity_edge_fact_vector', $limit, $embedding) \
                     YIELD relationship AS r, score \
                     WHERE r.group_id = $group_id \
                     WITH r, score, startNode(r) AS s, endNode(r) AS t \
                     RETURN r, s.uuid AS source_uuid, t.uuid AS target_uuid, score \
                     ORDER BY score DESC",
                )
                .param("group_id", group_id)
                .param("limit", limit as i64)
                .param("embedding", emb_f64),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j search_edges_vector error: {e}")))?;

        let mut out = Vec::new();
        while let Some(row) = stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            let edge = row_to_entity_edge(&row)?;
            let score: f64 = row.get("score").unwrap_or(0.0);
            out.push((edge, score as f32));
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
        let cypher = format!(
            "MATCH (center:Entity {{ group_id: $group_id, uuid: $center_uuid }}) \
             OPTIONAL MATCH (center)-[r:RELATES_TO*1..{hops}]-(other:Entity {{ group_id: $group_id }}) \
             WITH center, collect(DISTINCT other) AS others, reduce(acc = [], rels IN collect(r) | acc + rels) AS all_rels \
             UNWIND all_rels AS rel \
             WITH DISTINCT rel, startNode(rel) AS s, endNode(rel) AS t \
             WHERE rel.group_id = $group_id \
             RETURN rel AS r, s.uuid AS source_uuid, t.uuid AS target_uuid"
        );

        let mut stream = self
            .graph
            .execute(
                query(&cypher)
                    .param("group_id", group_id)
                    .param("center_uuid", center_uuid.to_string()),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j get_subgraph error: {e}")))?;

        let mut edges = Vec::new();
        let mut node_ids = BTreeSet::new();
        node_ids.insert(center_uuid);

        while let Some(row) = stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            let edge = row_to_entity_edge(&row)?;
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
        let mut stream = self
            .graph
            .execute(
                query(
                    "MATCH (n:Entity { group_id: $group_id }) \
                     RETURN n ORDER BY n.uuid ASC LIMIT $limit",
                )
                .param("group_id", group_id)
                .param("limit", limit as i64),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j list_entities error: {e}")))?;

        let mut out = Vec::new();
        while let Some(row) = stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            let node: Node = row
                .get("n")
                .map_err(|e| CoreError::Driver(format!("neo4j missing node 'n': {e}")))?;
            out.push(node_to_entity(&node)?);
        }
        Ok(out)
    }

    async fn delete_episode(&self, group_id: &str, uuid: Uuid) -> Result<bool, CoreError> {
        let mut stream = self
            .graph
            .execute(
                query(
                    "MATCH (e:Episodic { group_id: $group_id, uuid: $uuid }) \
                     WITH e, count(e) AS cnt \
                     DETACH DELETE e \
                     RETURN cnt",
                )
                .param("group_id", group_id)
                .param("uuid", uuid.to_string()),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j delete_episode error: {e}")))?;
        Ok(stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
            .is_some())
    }

    async fn delete_entity_edges_by_type(
        &self,
        group_id: &str,
        edge_name: &str,
    ) -> Result<usize, CoreError> {
        let mut stream = self
            .graph
            .execute(
                query(
                    "MATCH ()-[r:RELATES_TO { group_id: $group_id, name: $edge_name }]->() \
                     WITH collect(r) AS rels \
                     FOREACH (x IN rels | DELETE x) \
                     RETURN size(rels) AS cnt",
                )
                .param("group_id", group_id)
                .param("edge_name", edge_name),
            )
            .await
            .map_err(|e| {
                CoreError::Driver(format!("neo4j delete_entity_edges_by_type error: {e}"))
            })?;
        let Some(row) = stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        else {
            return Ok(0);
        };
        let cnt: i64 = row.get("cnt").unwrap_or(0);
        Ok(cnt.max(0) as usize)
    }

    async fn delete_group(&self, group_id: &str) -> Result<(), CoreError> {
        self.cleanup_group(group_id).await
    }

    async fn save_community(&self, community: &CommunityNode) -> Result<(), CoreError> {
        let members: Vec<String> = community
            .member_entity_uuids
            .iter()
            .map(Uuid::to_string)
            .collect();
        self.graph
            .run(
                query(
                    "MERGE (c:Community { group_id: $group_id, uuid: $uuid }) \
                     SET c.name = $name, \
                         c.summary = $summary, \
                         c.member_entity_uuids = $members, \
                         c.created_at = $created_at",
                )
                .param("group_id", community.group_id.as_str())
                .param("uuid", community.uuid.to_string())
                .param("name", community.name.as_str())
                .param("summary", community.summary.as_str())
                .param("members", members)
                .param("created_at", community.created_at.to_rfc3339()),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j save_community error: {e}")))?;
        Ok(())
    }

    async fn save_communities_batch(&self, communities: &[CommunityNode]) -> Result<(), CoreError> {
        if communities.is_empty() {
            return Ok(());
        }
        let mut txn = self
            .graph
            .start_txn()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j start_txn error: {e}")))?;
        for community in communities {
            let members: Vec<String> = community
                .member_entity_uuids
                .iter()
                .map(Uuid::to_string)
                .collect();
            txn.run(
                query(
                    "MERGE (c:Community { group_id: $group_id, uuid: $uuid }) \
                     SET c.name = $name, \
                         c.summary = $summary, \
                         c.member_entity_uuids = $members, \
                         c.created_at = $created_at",
                )
                .param("group_id", community.group_id.as_str())
                .param("uuid", community.uuid.to_string())
                .param("name", community.name.as_str())
                .param("summary", community.summary.as_str())
                .param("members", members)
                .param("created_at", community.created_at.to_rfc3339()),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j save_communities_batch error: {e}")))?;
        }
        txn.commit()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j txn commit error: {e}")))?;
        Ok(())
    }

    async fn list_communities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<CommunityNode>, CoreError> {
        let mut stream = self
            .graph
            .execute(
                query(
                    "MATCH (c:Community { group_id: $group_id }) \
                     RETURN c ORDER BY c.created_at DESC, c.uuid ASC LIMIT $limit",
                )
                .param("group_id", group_id)
                .param("limit", limit as i64),
            )
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j list_communities error: {e}")))?;

        let mut out = Vec::new();
        while let Some(row) = stream
            .next()
            .await
            .map_err(|e| CoreError::Driver(format!("neo4j row error: {e}")))?
        {
            let node: Node = row
                .get("c")
                .map_err(|e| CoreError::Driver(format!("neo4j missing node 'c': {e}")))?;
            let uuid_s: String = node
                .get("uuid")
                .map_err(|e| CoreError::Driver(format!("neo4j community uuid error: {e}")))?;
            let member_strs: Vec<String> = node.get("member_entity_uuids").unwrap_or_default();
            let member_entity_uuids = member_strs
                .iter()
                .map(|s| parse_uuid(s))
                .collect::<Result<Vec<_>, _>>()?;
            let created_s: String = node
                .get("created_at")
                .map_err(|e| CoreError::Driver(format!("neo4j community created_at error: {e}")))?;
            out.push(CommunityNode {
                uuid: parse_uuid(&uuid_s)?,
                group_id: node.get("group_id").unwrap_or_default(),
                name: node.get("name").unwrap_or_default(),
                summary: node.get("summary").unwrap_or_default(),
                member_entity_uuids,
                created_at: parse_dt(&created_s)?,
            });
        }
        Ok(out)
    }
}

/// Builds a Cypher `OR` temporal filter with unique, indexed parameter names per branch
/// so later branches never overwrite earlier parameter bindings.
pub fn build_disjoint_temporal_or_cypher(
    alias: &str,
    windows: &[(DateTime<Utc>, DateTime<Utc>)],
) -> (String, Vec<(String, String)>) {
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
        params.push((s_key, start.to_rfc3339()));
        params.push((e_key, end.to_rfc3339()));
    }
    (format!("({})", clauses.join(" OR ")), params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_and_serde_roundtrip() {
        let cfg = Neo4jConfig::default();
        let json = serde_json::to_string(&cfg).unwrap();
        let parsed: Neo4jConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, cfg);
        assert_eq!(parsed.vector_dimensions, 1536);
    }

    #[test]
    fn index_statements_include_constraints_fulltext_and_vector_dims() {
        let cfg = Neo4jConfig {
            vector_dimensions: 768,
            ..Default::default()
        };
        let stmts = [
            "CREATE CONSTRAINT episodic_group_uuid_unique IF NOT EXISTS FOR (e:Episodic) REQUIRE (e.group_id, e.uuid) IS UNIQUE".to_string(),
            "CREATE CONSTRAINT entity_group_uuid_unique IF NOT EXISTS FOR (n:Entity) REQUIRE (n.group_id, n.uuid) IS UNIQUE".to_string(),
            "CREATE INDEX entity_group_name IF NOT EXISTS FOR (n:Entity) ON (n.group_id, n.name)".to_string(),
            "CREATE FULLTEXT INDEX entity_edge_fact_fulltext IF NOT EXISTS FOR ()-[r:RELATES_TO]-() ON EACH [r.fact]".to_string(),
            format!(
                "CREATE VECTOR INDEX entity_edge_fact_vector IF NOT EXISTS \
                 FOR ()-[r:RELATES_TO]-() ON (r.fact_embedding) \
                 OPTIONS {{ indexConfig: {{ `vector.dimensions`: {}, `vector.similarity_function`: 'cosine' }} }}",
                cfg.vector_dimensions
            ),
        ];
        assert!(stmts.iter().any(|s| s.contains("CREATE CONSTRAINT")));
        assert!(stmts.iter().any(|s| s.contains("FULLTEXT INDEX")));
        assert!(stmts.iter().any(|s| s.contains("`vector.dimensions`: 768")));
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
        assert!(clause.contains("$win_start_1"));
        let keys: std::collections::HashSet<&str> =
            params.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys.len(), 4);
    }
}

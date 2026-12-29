//! Verifies `CommunityNode`, provenance `EpisodicEdge`, subtype labels, and
//! delete/cleanup scoping across `grafeo` (always) and `neo4j`, `falkordb`, `dgraph`
//! when their env vars (`NEO4J_URI`, `FALKORDB_URL`, `DGRAPH_ADDR`) are set.

use std::path::PathBuf;

use chrono::Utc;
use temporalgraph_core::{
    CommunityNode, EntityEdge, EntityNode, EpisodeSource, EpisodicEdge, EpisodicNode, GraphDriver,
};
use temporalgraph_driver_grafeo::{GrafeoConfig, GrafeoDriver};
use uuid::Uuid;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn verify_driver<D: GraphDriver>(drv: &D, label: &str) -> anyhow::Result<()> {
    let group_id = format!("schema-parity-{label}-{}", Uuid::new_v4());
    let now = Utc::now();

    let ep = EpisodicNode {
        uuid: Uuid::new_v4(),
        group_id: group_id.clone(),
        name: "ep-schema".to_string(),
        source: EpisodeSource::Message,
        source_description: "test".to_string(),
        content: "Alice manages Bob".to_string(),
        valid_at: now,
        invalid_at: None,
        created_at: now,
        expired_at: None,
        entity_edges: vec![],
    };
    let alice = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group_id.clone(),
        name: "Alice".to_string(),
        labels: vec!["Employee".to_string()],
        summary: "Manager".to_string(),
        attributes: serde_json::json!({"nested": {"level": 3}}),
        name_embedding: None,
        valid_at: now,
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let bob = EntityNode {
        uuid: Uuid::new_v4(),
        name: "Bob".to_string(),
        ..alice.clone()
    };
    let ep_edge = EpisodicEdge {
        uuid: Uuid::new_v4(),
        group_id: group_id.clone(),
        source_node_uuid: ep.uuid,
        target_node_uuid: alice.uuid,
        valid_at: now,
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let rel = EntityEdge {
        uuid: Uuid::new_v4(),
        group_id: group_id.clone(),
        source_node_uuid: alice.uuid,
        target_node_uuid: bob.uuid,
        name: "MANAGES".to_string(),
        fact: "Alice manages Bob".to_string(),
        fact_embedding: None,
        episodes: vec![ep.uuid],
        attributes: serde_json::json!({}),
        valid_at: now,
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let comm = CommunityNode {
        uuid: Uuid::new_v4(),
        group_id: group_id.clone(),
        name: "Community-1".to_string(),
        summary: "Members: Alice, Bob".to_string(),
        member_entity_uuids: vec![alice.uuid, bob.uuid],
        created_at: now,
    };

    drv.save_episode(&ep).await?;
    drv.save_entity(&alice).await?;
    drv.save_entity(&bob).await?;
    drv.save_episodic_edge(&ep_edge).await?;
    drv.save_entity_edge(&rel).await?;
    drv.save_community(&comm).await?;

    assert_eq!(drv.list_communities(&group_id, 10).await?.len(), 1);
    assert_eq!(
        drv.delete_entity_edges_by_type(&group_id, "MANAGES")
            .await?,
        1
    );
    assert!(drv.delete_episode(&group_id, ep.uuid).await?);
    drv.delete_group(&group_id).await?;
    assert!(drv.list_entities(&group_id, 10).await?.is_empty());
    assert!(drv.list_communities(&group_id, 10).await?.is_empty());

    println!("verify_schema_parity ({label}): PASS");
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let dir = std::env::temp_dir().join(format!("temporalgraph-ex-sp-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&dir)?;
    let _guard = TempDirGuard(dir.clone());
    let grafeo = GrafeoDriver::open(GrafeoConfig {
        data_dir: Some(dir),
        ..Default::default()
    })?;
    verify_driver(&grafeo, "grafeo").await?;

    #[cfg(feature = "neo4j")]
    if let Ok(uri) = std::env::var("NEO4J_URI") {
        use temporalgraph_driver_neo4j::{Neo4jConfig, Neo4jDriver};
        let drv = Neo4jDriver::connect(Neo4jConfig {
            uri,
            user: std::env::var("NEO4J_USER").unwrap_or_else(|_| "neo4j".to_string()),
            password: std::env::var("NEO4J_PASSWORD").unwrap_or_else(|_| "testpass".to_string()),
            vector_dimensions: 4,
            ..Default::default()
        })
        .await?;
        drv.ensure_indexes().await?;
        verify_driver(&drv, "neo4j").await?;
    }

    #[cfg(feature = "falkordb")]
    if let Ok(url) = std::env::var("FALKORDB_URL") {
        use temporalgraph_driver_falkordb::{FalkorDbConfig, FalkorDbDriver};
        let drv = FalkorDbDriver::connect(FalkorDbConfig {
            url,
            graph_name: format!("temporalgraph_sp_{}", Uuid::new_v4()),
            vector_dimensions: 4,
        })
        .await?;
        drv.ensure_indexes().await?;
        verify_driver(&drv, "falkordb").await?;
        drv.delete_graph().await?;
    }

    #[cfg(feature = "dgraph")]
    if let Ok(endpoint) = std::env::var("DGRAPH_ADDR") {
        use temporalgraph_driver_dgraph::{DgraphConfig, DgraphDriver};
        let drv = DgraphDriver::connect(DgraphConfig { endpoint }).await?;
        drv.ensure_schema().await?;
        verify_driver(&drv, "dgraph").await?;
    }

    Ok(())
}

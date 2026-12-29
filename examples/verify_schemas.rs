//! Verifies the schema/index/cleanup behavior documented in `docs/schemas.md`.
//!
//! Always verifies embedded `grafeo` (`snapshot.json`). When `NEO4J_URI`, `FALKORDB_URL`,
//! or `DGRAPH_ADDR` are set (and the matching backend feature is enabled), also verifies
//! those live backends.

use std::path::PathBuf;

use chrono::Utc;
use temporalgraph_core::{EntityNode, GraphDriver};
use temporalgraph_driver_grafeo::{GrafeoConfig, GrafeoDriver};
use uuid::Uuid;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // 1. Grafeo embedded snapshot.json verification
    let dir = std::env::temp_dir().join(format!("temporalgraph-ex-schema-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&dir)?;
    let _guard = TempDirGuard(dir.clone());
    let group_id = format!("schema-verify-{}", Uuid::new_v4());
    let node = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group_id.clone(),
        name: "SchemaProbe".to_string(),
        labels: vec!["Entity".to_string()],
        summary: "Probe".to_string(),
        attributes: serde_json::json!({}),
        name_embedding: None,
        valid_at: Utc::now(),
        invalid_at: None,
        created_at: Utc::now(),
        expired_at: None,
    };
    {
        let drv = GrafeoDriver::open(GrafeoConfig {
            data_dir: Some(dir.clone()),
            ..Default::default()
        })?;
        drv.save_entity(&node).await?;
        assert!(dir.join("snapshot.json").exists());
    }
    let reopened = GrafeoDriver::open(GrafeoConfig {
        data_dir: Some(dir),
        ..Default::default()
    })?;
    assert!(reopened.get_entity(&group_id, node.uuid).await?.is_some());
    println!("verify_schemas (grafeo): PASS");

    // 2. Optional Neo4j verification when NEO4J_URI is set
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
        assert_eq!(drv.index_statements().len(), 5);
        drv.save_entity(&node).await?;
        drv.cleanup_group(&group_id).await?;
        assert!(drv.get_entity(&group_id, node.uuid).await?.is_none());
        println!("verify_schemas (neo4j): PASS");
    }

    // 3. Optional FalkorDB verification when FALKORDB_URL is set
    #[cfg(feature = "falkordb")]
    if let Ok(url) = std::env::var("FALKORDB_URL") {
        use temporalgraph_driver_falkordb::{FalkorDbConfig, FalkorDbDriver};
        let drv = FalkorDbDriver::connect(FalkorDbConfig {
            url,
            graph_name: format!("temporalgraph_schema_{}", Uuid::new_v4()),
            vector_dimensions: 4,
        })
        .await?;
        drv.ensure_indexes_for_group(&group_id).await?;
        assert_eq!(drv.index_statements().len(), 5);
        drv.save_entity(&node).await?;
        drv.delete_group_graph(&group_id).await?;
        assert!(drv.get_entity(&group_id, node.uuid).await?.is_none());
        drv.delete_graph().await?;
        println!("verify_schemas (falkordb): PASS");
    }

    // 4. Optional Dgraph verification when DGRAPH_ADDR is set
    #[cfg(feature = "dgraph")]
    if let Ok(endpoint) = std::env::var("DGRAPH_ADDR") {
        use temporalgraph_driver_dgraph::{DgraphConfig, DgraphDriver};
        let drv = DgraphDriver::connect(DgraphConfig { endpoint }).await?;
        drv.ensure_schema().await?;
        drv.save_entity(&node).await?;
        drv.cleanup_group(&group_id).await?;
        assert!(drv.get_entity(&group_id, node.uuid).await?.is_none());
        println!("verify_schemas (dgraph): PASS");
    }

    Ok(())
}

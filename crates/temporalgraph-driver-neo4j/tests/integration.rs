#![cfg(feature = "integration")]

use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use temporalgraph_core::test_support::{
    run_capability_honesty_suite, run_concurrency_contract_suite, run_core10_parity_suite,
    run_differential_parity_suite, run_driver_contract_suite, run_edge_case_contract_suite,
    run_episodic_temporal_suite, run_graphiti_feature_suite,
};
use temporalgraph_core::{CoreError, EntityEdge, EntityNode, GraphDriver};
use temporalgraph_driver_neo4j::{Neo4jConfig, Neo4jDriver};
use uuid::Uuid;

async fn connect_neo4j_with_retry() -> Arc<Neo4jDriver> {
    let uri = std::env::var("NEO4J_URI").unwrap_or_else(|_| "bolt://127.0.0.1:7687".to_string());
    let user = std::env::var("NEO4J_USER").unwrap_or_else(|_| "neo4j".to_string());
    let password = std::env::var("NEO4J_PASSWORD").unwrap_or_else(|_| "testpass".to_string());

    let mut last_err = None;
    for attempt in 0..12 {
        let cfg = Neo4jConfig {
            uri: uri.clone(),
            user: user.clone(),
            password: password.clone(),
            vector_dimensions: 4,
            ..Default::default()
        };
        match Neo4jDriver::connect(cfg).await {
            Ok(driver) => match driver.health_check().await {
                Ok(()) => return Arc::new(driver),
                Err(e) => last_err = Some(e),
            },
            Err(e) => last_err = Some(e),
        }
        if attempt < 11 {
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }
    panic!(
        "failed to connect to Neo4j after bounded retries: {:?}",
        last_err
    );
}

#[tokio::test]
#[ignore = "requires running Neo4j instance (set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)"]
async fn neo4j_contract_suite() {
    let driver = connect_neo4j_with_retry().await;
    driver.ensure_indexes().await.expect("ensure_indexes");
    driver
        .ensure_indexes()
        .await
        .expect("ensure_indexes idempotent");
    assert_eq!(driver.capabilities().driver_name, "neo4j");
    run_driver_contract_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Neo4j instance (set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)"]
async fn neo4j_concurrency_suite() {
    let driver = connect_neo4j_with_retry().await;
    driver.ensure_indexes().await.expect("ensure_indexes");
    run_concurrency_contract_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Neo4j instance (set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)"]
async fn neo4j_edge_case_suite() {
    let driver = connect_neo4j_with_retry().await;
    driver.ensure_indexes().await.expect("ensure_indexes");
    run_edge_case_contract_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Neo4j instance (set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)"]
async fn neo4j_capability_honesty_suite() {
    let driver = connect_neo4j_with_retry().await;
    driver.ensure_indexes().await.expect("ensure_indexes");
    run_capability_honesty_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Neo4j instance (set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)"]
async fn neo4j_graphiti_feature_suite() {
    let driver = connect_neo4j_with_retry().await;
    driver.ensure_indexes().await.expect("ensure_indexes");
    run_graphiti_feature_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Neo4j instance (set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)"]
async fn neo4j_differential_parity_suite() {
    let driver = connect_neo4j_with_retry().await;
    driver.ensure_indexes().await.expect("ensure_indexes");
    run_differential_parity_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Neo4j instance (set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)"]
async fn neo4j_episodic_temporal_suite() {
    let driver = connect_neo4j_with_retry().await;
    driver.ensure_indexes().await.expect("ensure_indexes");
    run_episodic_temporal_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Neo4j instance (set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)"]
async fn neo4j_core10_parity_suite() {
    let driver = connect_neo4j_with_retry().await;
    driver.ensure_indexes().await.expect("ensure_indexes");
    run_core10_parity_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Neo4j instance (set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)"]
async fn neo4j_index_idempotency_and_atomic_rollback() {
    let driver = connect_neo4j_with_retry().await;

    // Explicit back-to-back index idempotency check
    driver.ensure_indexes().await.expect("ensure_indexes #1");
    driver.ensure_indexes().await.expect("ensure_indexes #2");

    let group_id = format!("neo4j-atomic-{}", Uuid::new_v4());
    let now = Utc::now();
    let alice = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group_id.clone(),
        name: "Alice".to_string(),
        labels: vec!["Person".to_string()],
        summary: "Engineer".to_string(),
        attributes: serde_json::json!({}),
        name_embedding: None,
        valid_at: now,
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let acme = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group_id.clone(),
        name: "Acme".to_string(),
        ..alice.clone()
    };
    let globex = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group_id.clone(),
        name: "Globex".to_string(),
        ..alice.clone()
    };
    driver.save_entity(&alice).await.expect("save alice");
    driver.save_entity(&acme).await.expect("save acme");
    driver.save_entity(&globex).await.expect("save globex");

    let old_edge = EntityEdge {
        uuid: Uuid::new_v4(),
        group_id: group_id.clone(),
        source_node_uuid: alice.uuid,
        target_node_uuid: acme.uuid,
        name: "WORKS_AT".to_string(),
        fact: "Alice works at Acme".to_string(),
        fact_embedding: Some(vec![1.0, 0.0, 0.5, 1.0]),
        episodes: Vec::new(),
        attributes: serde_json::json!({}),
        valid_at: now,
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    driver.save_entity_edge(&old_edge).await.expect("save old");

    // Failing transactional apply_edge_delta: valid upsert + invalid-dim upsert after invalidation
    let valid_candidate = EntityEdge {
        uuid: Uuid::new_v4(),
        target_node_uuid: globex.uuid,
        fact: "Alice works at Globex".to_string(),
        fact_embedding: Some(vec![0.0, 1.0, 0.5, 1.0]),
        ..old_edge.clone()
    };
    let bad_candidate = EntityEdge {
        uuid: Uuid::new_v4(),
        target_node_uuid: globex.uuid,
        fact: "Alice invalid dim".to_string(),
        fact_embedding: Some(vec![1.0; 17]), // mismatched dims (expected 4)
        ..old_edge.clone()
    };

    let err = driver
        .apply_edge_delta(
            &group_id,
            &[(old_edge.uuid, now, now)],
            &[valid_candidate.clone(), bad_candidate.clone()],
        )
        .await
        .expect_err("apply_edge_delta must fail on mismatched embedding dims");
    assert!(matches!(err, CoreError::Driver(_)));

    // Verify atomic rollback: old_edge was NOT invalidated and valid_candidate was NOT committed
    let untouched = driver
        .get_entity_edge(&group_id, old_edge.uuid)
        .await
        .expect("get old_edge after rollback")
        .expect("old_edge still exists");
    assert_eq!(untouched.invalid_at, None);
    assert_eq!(untouched.expired_at, None);
    assert!(
        driver
            .get_entity_edge(&group_id, valid_candidate.uuid)
            .await
            .expect("check valid_candidate rollback")
            .is_none()
    );

    // Succeeding atomic apply_edge_delta
    driver
        .apply_edge_delta(
            &group_id,
            &[(old_edge.uuid, now, now)],
            std::slice::from_ref(&valid_candidate),
        )
        .await
        .expect("apply_edge_delta succeeds");

    let preserved = driver
        .get_entity_edge(&group_id, old_edge.uuid)
        .await
        .expect("get old")
        .expect("old edge preserved");
    assert!(preserved.invalid_at.is_some());
    assert!(preserved.expired_at.is_some());

    driver
        .cleanup_group(&group_id)
        .await
        .expect("cleanup_group");
}

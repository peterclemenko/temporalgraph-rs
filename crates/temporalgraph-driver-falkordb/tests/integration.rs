#![cfg(feature = "integration")]

use std::sync::Arc;

use chrono::Utc;
use temporalgraph_core::test_support::{
    ContractMockLlm, run_capability_honesty_suite, run_concurrency_contract_suite,
    run_core10_parity_suite, run_differential_parity_suite, run_driver_contract_suite,
    run_edge_case_contract_suite, run_episodic_temporal_suite, run_graphiti_feature_suite,
};
use temporalgraph_core::{EntityNode, GraphDriver, TemporalEngine};
use temporalgraph_driver_falkordb::{FalkorDbConfig, FalkorDbDriver};
use uuid::Uuid;

async fn connect_falkordb(prefix: &str) -> Arc<FalkorDbDriver> {
    let url = std::env::var("FALKORDB_URL")
        .or_else(|_| std::env::var("REDIS_URL"))
        .unwrap_or_else(|_| "redis://127.0.0.1:6379".to_string());
    let graph_name = format!("temporalgraph_{prefix}_{}", Uuid::new_v4());

    let driver = Arc::new(
        FalkorDbDriver::connect(FalkorDbConfig {
            url,
            graph_name,
            vector_dimensions: 4,
        })
        .await
        .expect("connect to falkordb"),
    );
    driver.ensure_indexes().await.expect("ensure_indexes");
    driver
}

#[tokio::test]
#[ignore = "requires running FalkorDB instance (set FALKORDB_URL or REDIS_URL)"]
async fn falkordb_contract_suite() {
    let driver = connect_falkordb("contract").await;
    assert_eq!(driver.capabilities().driver_name, "falkordb");
    run_driver_contract_suite(driver.clone()).await;
    driver.delete_graph().await.expect("delete_graph");
}

#[tokio::test]
#[ignore = "requires running FalkorDB instance (set FALKORDB_URL or REDIS_URL)"]
async fn falkordb_concurrency_suite() {
    let driver = connect_falkordb("concurrency").await;
    run_concurrency_contract_suite(driver.clone()).await;
    driver.delete_graph().await.expect("delete_graph");
}

#[tokio::test]
#[ignore = "requires running FalkorDB instance (set FALKORDB_URL or REDIS_URL)"]
async fn falkordb_edge_case_suite() {
    let driver = connect_falkordb("edge").await;
    run_edge_case_contract_suite(driver.clone()).await;
    driver.delete_graph().await.expect("delete_graph");
}

#[tokio::test]
#[ignore = "requires running FalkorDB instance (set FALKORDB_URL or REDIS_URL)"]
async fn falkordb_capability_honesty_suite() {
    let driver = connect_falkordb("caps").await;
    run_capability_honesty_suite(driver.clone()).await;
    driver.delete_graph().await.expect("delete_graph");
}

#[tokio::test]
#[ignore = "requires running FalkorDB instance (set FALKORDB_URL or REDIS_URL)"]
async fn falkordb_graphiti_feature_suite() {
    let driver = connect_falkordb("graphiti").await;
    run_graphiti_feature_suite(driver.clone()).await;
    driver.delete_graph().await.expect("delete_graph");
}

#[tokio::test]
#[ignore = "requires running FalkorDB instance (set FALKORDB_URL or REDIS_URL)"]
async fn falkordb_differential_parity_suite() {
    let driver = connect_falkordb("diff").await;
    run_differential_parity_suite(driver.clone()).await;
    driver.delete_graph().await.expect("delete_graph");
}

#[tokio::test]
#[ignore = "requires running FalkorDB instance (set FALKORDB_URL or REDIS_URL)"]
async fn falkordb_episodic_temporal_suite() {
    let driver = connect_falkordb("episodic").await;
    run_episodic_temporal_suite(driver.clone()).await;
    driver.delete_graph().await.expect("delete_graph");
}

#[tokio::test]
#[ignore = "requires running FalkorDB instance (set FALKORDB_URL or REDIS_URL)"]
async fn falkordb_core10_parity_suite() {
    let driver = connect_falkordb("core10").await;
    run_core10_parity_suite(driver.clone()).await;
    driver.delete_graph().await.expect("delete_graph");
}

#[tokio::test]
#[ignore = "requires running FalkorDB instance (set FALKORDB_URL or REDIS_URL)"]
async fn falkordb_fulltext_endpoints_and_clear_data_isolation() {
    let driver = connect_falkordb("ft_endpoints").await;
    let g_a = format!("ft-a-{}", Uuid::new_v4());
    let g_b = format!("ft-b-{}", Uuid::new_v4());

    let llm = Arc::new(ContractMockLlm::new(
        driver.clone(),
        vec![g_a.clone(), g_b.clone()],
    ));
    let engine = TemporalEngine::new(driver.clone(), llm);

    let e_a = engine
        .add_triplet(
            &g_a,
            "Alice",
            "Acme",
            "WORKS_AT",
            "Alice works at Acme_Corp",
            None,
        )
        .await
        .expect("add_triplet group A");
    let e_b = engine
        .add_triplet(
            &g_b,
            "Bob",
            "Globex",
            "WORKS_AT",
            "Bob works at Globex_Corp",
            None,
        )
        .await
        .expect("add_triplet group B");

    // Fulltext search reads startNode(r).uuid / endNode(r).uuid directly from matched relationship
    let hits_a = driver
        .search_edges_text(&g_a, "Acme_Corp", 5)
        .await
        .expect("fulltext search group A");
    assert_eq!(hits_a.len(), 1);
    assert_eq!(hits_a[0].uuid, e_a.uuid);
    assert_eq!(hits_a[0].source_node_uuid, e_a.source_node_uuid);
    assert_eq!(hits_a[0].target_node_uuid, e_a.target_node_uuid);

    // Underscore token query is safe and returns both matching facts in group A without error
    let underscore_hits = driver
        .search_edges_text(&g_a, "_", 5)
        .await
        .expect("underscore fulltext search");
    assert_eq!(underscore_hits.len(), 1);

    // clear_data([g_a]) deletes only g_a's graph key, leaving g_b completely intact
    engine
        .clear_data(std::slice::from_ref(&g_a))
        .await
        .expect("clear_data group A");
    assert!(driver.list_entities(&g_a, 10).await.unwrap().is_empty());

    let hits_b = driver
        .search_edges_text(&g_b, "Globex_Corp", 5)
        .await
        .expect("group B must remain intact");
    assert_eq!(hits_b.len(), 1);
    assert_eq!(hits_b[0].uuid, e_b.uuid);

    engine
        .clear_data(std::slice::from_ref(&g_b))
        .await
        .expect("clear_data group B");
    driver.delete_graph().await.expect("delete_graph");
}

#[tokio::test]
#[ignore = "requires running FalkorDB instance (set FALKORDB_URL or REDIS_URL)"]
async fn falkordb_index_idempotency_and_graph_isolation() {
    let driver = connect_falkordb("isolation").await;

    // Verify ensure_indexes and ensure_indexes_for_group are idempotent
    driver.ensure_indexes().await.expect("ensure_indexes #1");
    driver.ensure_indexes().await.expect("ensure_indexes #2");

    let run_id = Uuid::new_v4();
    let group_a = format!("iso-a-{run_id}");
    let group_b = format!("iso-b-{run_id}");
    driver
        .ensure_indexes_for_group(&group_a)
        .await
        .expect("ensure_indexes_for_group A #1");
    driver
        .ensure_indexes_for_group(&group_a)
        .await
        .expect("ensure_indexes_for_group A #2");

    let now = Utc::now();
    let node_a = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group_a.clone(),
        name: "AlphaEntity".to_string(),
        labels: vec!["Entity".to_string()],
        summary: "Group A entity".to_string(),
        attributes: serde_json::json!({}),
        name_embedding: None,
        valid_at: now,
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    let node_b = EntityNode {
        uuid: Uuid::new_v4(),
        group_id: group_b.clone(),
        name: "BetaEntity".to_string(),
        labels: vec!["Entity".to_string()],
        summary: "Group B entity".to_string(),
        attributes: serde_json::json!({}),
        name_embedding: None,
        valid_at: now,
        invalid_at: None,
        created_at: now,
        expired_at: None,
    };
    driver.save_entity(&node_a).await.expect("save node_a");
    driver.save_entity(&node_b).await.expect("save node_b");

    // Delete group A's isolated graph key and verify group B is completely unaffected
    driver
        .delete_group_graph(&group_a)
        .await
        .expect("delete_group_graph A");

    assert!(
        driver
            .get_entity(&group_a, node_a.uuid)
            .await
            .expect("get node_a after delete")
            .is_none()
    );
    let fetched_b = driver
        .get_entity(&group_b, node_b.uuid)
        .await
        .expect("get node_b after deleting group_a")
        .expect("group B entity must remain intact");
    assert_eq!(fetched_b.name, "BetaEntity");

    driver
        .delete_group_graph(&group_b)
        .await
        .expect("delete_group_graph B");
    driver.delete_graph().await.expect("delete_graph");
}

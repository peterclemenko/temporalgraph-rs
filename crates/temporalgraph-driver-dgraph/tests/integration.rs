#![cfg(feature = "integration")]

use std::sync::Arc;

use chrono::{TimeZone, Utc};
use temporalgraph_core::test_support::{
    ContractMockLlm, run_capability_honesty_suite, run_concurrency_contract_suite,
    run_core10_parity_suite, run_differential_parity_suite, run_driver_contract_suite,
    run_edge_case_contract_suite, run_episodic_temporal_suite, run_graphiti_feature_suite,
};
use temporalgraph_core::{EpisodeInput, EpisodeSource, GraphDriver, SearchQuery, TemporalEngine};
use temporalgraph_driver_dgraph::{DgraphConfig, DgraphDriver};
use uuid::Uuid;

async fn connect_dgraph() -> Arc<DgraphDriver> {
    let endpoint = std::env::var("DGRAPH_ADDR")
        .or_else(|_| std::env::var("DGRAPH_ENDPOINT"))
        .unwrap_or_else(|_| "http://127.0.0.1:9080".to_string());

    let driver = Arc::new(
        DgraphDriver::connect(DgraphConfig { endpoint })
            .await
            .expect("connect to dgraph"),
    );
    driver.ensure_schema().await.expect("ensure_schema");
    driver
}

#[tokio::test]
#[ignore = "requires running Dgraph Alpha instance (set DGRAPH_ADDR)"]
async fn dgraph_contract_suite() {
    let driver = connect_dgraph().await;
    assert_eq!(driver.capabilities().driver_name, "dgraph");
    assert!(!driver.capabilities().supports_vector_search);
    run_driver_contract_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Dgraph Alpha instance (set DGRAPH_ADDR)"]
async fn dgraph_concurrency_suite() {
    let driver = connect_dgraph().await;
    run_concurrency_contract_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Dgraph Alpha instance (set DGRAPH_ADDR)"]
async fn dgraph_edge_case_suite() {
    let driver = connect_dgraph().await;
    run_edge_case_contract_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Dgraph Alpha instance (set DGRAPH_ADDR)"]
async fn dgraph_capability_honesty_suite() {
    let driver = connect_dgraph().await;
    run_capability_honesty_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Dgraph Alpha instance (set DGRAPH_ADDR)"]
async fn dgraph_graphiti_feature_suite() {
    let driver = connect_dgraph().await;
    run_graphiti_feature_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Dgraph Alpha instance (set DGRAPH_ADDR)"]
async fn dgraph_differential_parity_suite() {
    let driver = connect_dgraph().await;
    run_differential_parity_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Dgraph Alpha instance (set DGRAPH_ADDR)"]
async fn dgraph_episodic_temporal_suite() {
    let driver = connect_dgraph().await;
    run_episodic_temporal_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Dgraph Alpha instance (set DGRAPH_ADDR)"]
async fn dgraph_core10_parity_suite() {
    let driver = connect_dgraph().await;
    run_core10_parity_suite(driver).await;
}

#[tokio::test]
#[ignore = "requires running Dgraph Alpha instance (set DGRAPH_ADDR)"]
async fn dgraph_schema_idempotency_rrf_parity_and_cleanup() {
    let driver = connect_dgraph().await;

    // Schema-alter idempotency
    driver.ensure_schema().await.expect("ensure_schema #1");
    driver.ensure_schema().await.expect("ensure_schema #2");

    let group_id = format!("dgraph-rrf-cleanup-{}", Uuid::new_v4());
    let llm = Arc::new(ContractMockLlm::new(driver.clone(), vec![group_id.clone()]));
    let engine = TemporalEngine::new(driver.clone(), llm);

    let ep1 = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("dgraph-t1".to_string()),
            group_id: group_id.clone(),
            name: "rrf-ep1".to_string(),
            source: EpisodeSource::Message,
            source_description: "rrf".to_string(),
            content: "Alice | WORKS_AT | Acme | Alice works at Acme robotics".to_string(),
            reference_time: Utc.with_ymd_and_hms(2024, 1, 10, 0, 0, 0).unwrap(),
        })
        .await
        .expect("ingest ep1");
    assert_eq!(ep1.edges_created, 1);

    let ep2 = engine
        .ingest_episode(EpisodeInput {
            uuid: None,
            tenant_id: Some("dgraph-t1".to_string()),
            group_id: group_id.clone(),
            name: "rrf-ep2".to_string(),
            source: EpisodeSource::Message,
            source_description: "rrf".to_string(),
            content: "Bob | CONSULTS_FOR | Acme | Bob consults for Acme".to_string(),
            reference_time: Utc.with_ymd_and_hms(2024, 2, 10, 0, 0, 0).unwrap(),
        })
        .await
        .expect("ingest ep2");
    assert_eq!(ep2.edges_created, 1);

    // Rust-side RRF fusion parity when supports_vector_search is false:
    // fulltext + BFS/fallback signals still rank matching facts deterministically.
    let results = engine
        .search(SearchQuery::new(&group_id, "Alice robotics"))
        .await
        .expect("rust-side RRF search");
    assert!(!results.is_empty());
    assert_eq!(results[0].edge.fact, "Alice works at Acme robotics");
    assert!(results[0].score > 0.0);

    // Deterministic cleanup_group verification: confirm zero leftover nodes/edges
    driver
        .cleanup_group(&group_id)
        .await
        .expect("cleanup_group");
    assert!(
        driver
            .list_episodes(&group_id, 10)
            .await
            .expect("list_episodes after cleanup")
            .is_empty()
    );
    assert!(
        driver
            .find_entity_by_name(&group_id, "Alice")
            .await
            .expect("find Alice after cleanup")
            .is_none()
    );
    assert!(
        driver
            .search_edges_text(&group_id, "robotics", 10)
            .await
            .expect("search_edges_text after cleanup")
            .is_empty()
    );
}

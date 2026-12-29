#![cfg(feature = "integration-tests")]

use temporalgraph_core::GraphDriver;
use temporalgraph_driver_falkordb::{FalkorDbConfig, FalkorDbDriver};

#[tokio::test]
async fn falkordb_container_roundtrip() {
    let url =
        std::env::var("FALKORDB_URL").unwrap_or_else(|_| "redis://127.0.0.1:6379".to_string());
    let graph_name =
        std::env::var("FALKORDB_GRAPH").unwrap_or_else(|_| "temporalgraph_test".to_string());

    let driver = FalkorDbDriver::connect(FalkorDbConfig { url, graph_name })
        .await
        .expect("connect to falkordb");

    driver.health_check().await.expect("health_check");
    driver.ensure_indexes().await.expect("ensure_indexes");
    assert_eq!(driver.capabilities().driver_name, "falkordb");
}

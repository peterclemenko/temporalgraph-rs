#![cfg(feature = "integration-tests")]

use temporalgraph_core::GraphDriver;
use temporalgraph_driver_dgraph::{DgraphConfig, DgraphDriver};

#[tokio::test]
async fn dgraph_container_roundtrip() {
    let endpoint =
        std::env::var("DGRAPH_ENDPOINT").unwrap_or_else(|_| "http://127.0.0.1:9080".to_string());

    let driver = DgraphDriver::connect(DgraphConfig { endpoint })
        .await
        .expect("connect to dgraph");

    driver.health_check().await.expect("health_check");
    driver.ensure_schema().await.expect("ensure_schema");
    assert_eq!(driver.capabilities().driver_name, "dgraph");
}

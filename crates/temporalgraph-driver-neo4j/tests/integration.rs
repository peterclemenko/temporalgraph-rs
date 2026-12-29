#![cfg(feature = "integration-tests")]

use temporalgraph_core::GraphDriver;
use temporalgraph_driver_neo4j::{Neo4jConfig, Neo4jDriver};

#[tokio::test]
async fn neo4j_container_roundtrip() {
    let uri = std::env::var("NEO4J_URI").unwrap_or_else(|_| "127.0.0.1:7687".to_string());
    let user = std::env::var("NEO4J_USER").unwrap_or_else(|_| "neo4j".to_string());
    let password = std::env::var("NEO4J_PASSWORD").unwrap_or_else(|_| "password".to_string());

    let driver = Neo4jDriver::connect(Neo4jConfig {
        uri,
        user,
        password,
        ..Default::default()
    })
    .await
    .expect("connect to neo4j");

    driver.health_check().await.expect("health_check");
    driver.ensure_indexes().await.expect("ensure_indexes");
    assert_eq!(driver.capabilities().driver_name, "neo4j");
}

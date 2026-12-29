use std::sync::Arc;

use temporalgraph_core::InMemoryGraphDriver;
use temporalgraph_core::test_support::run_episodic_temporal_suite;

#[tokio::test]
async fn in_memory_passes_episodic_temporal_suite() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    run_episodic_temporal_suite(driver).await;
}

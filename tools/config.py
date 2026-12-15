"""Settings shared by all tools."""
import os

PROJECT = os.getenv("OTEL_DEMO_PROJECT", "opentelemetry-demo")
HIDDEN = {"flagd", "flagd-ui"}  # anti-cheat: agent never sees the flag system
# anti-cheat: the demo's flag names, so the last guard in tools/server.py can catch
# any that slip past scrub(). Copied from opentelemetry-demo/src/flagd/demo.flagd.json;
# tests/test_scrub.py fails if that file gains a flag missing from this list.
FLAG_NAMES = (
    "adFailure", "adHighCpu", "adManualGc", "aiRunawayAgent", "aiSlowResponse",
    "cartFailure", "cartMetricCardinalityOverflow", "emailMemoryLeak", "emitRawPii",
    "failedReadinessProbe", "imageSlowLoad", "intlShippingSlowdown", "kafkaConsumerDead",
    "kafkaQueueProblems", "loadGeneratorFloodHomepage", "paymentFailure",
    "paymentUnreachable", "productCatalogFailure", "productCatalogLockContention",
    "recommendationCacheFailure", "valkeyMemoryPressure", "webInteractionSlowdown",
)

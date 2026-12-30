"""Settings shared by all tools."""
import os
from pathlib import Path

from dotenv import dotenv_values

DEFAULT_PROJECT = "opentelemetry-demo"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def _project() -> str:
    """The demo's Docker Compose project: environment, else .env, else the default.

    .env is read here because `python -m tools.baseline` does not load it. A blank value
    means the default, never "any project".
    """
    for value in (os.getenv("OTEL_DEMO_PROJECT"), dotenv_values(ENV_FILE).get("OTEL_DEMO_PROJECT")):
        if value and value.strip():
            return value.strip()
    return DEFAULT_PROJECT


PROJECT = _project()  # only this project's containers are visible (tools/shop_containers.py)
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

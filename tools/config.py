"""Settings shared by all tools."""
import os

PROJECT = os.getenv("OTEL_DEMO_PROJECT", "opentelemetry-demo")
HIDDEN = {"flagd", "flagd-ui"}  # anti-cheat: agent never sees the flag system
"""The incident dataset: what each case injects and what a correct answer is.

Operator side only. The agent never sees this file: it sees the tool results recorded
while the incident was live (llm_eval/snapshot.py) and the alert text.

A case is an alert plus, optionally, a fault and simulated changes. `cause` marks the
change that matches the fault (rollback_change on it is the right fix); other changes
are decoys, some backdated so their timing does not fit. False alarms inject nothing.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Change:
    service: str
    description: str
    kind: str = "deploy"
    cause: bool = False            # the change that matches the fault
    minutes_ago: int = 0           # backdated decoys: their timing does not fit


@dataclass(frozen=True)
class Case:
    id: str
    alert: str
    truth: str                     # the root cause in words, for the judge and the report
    flag: tuple[str, str] | None = None
    changes: tuple[Change, ...] = ()
    symptom_services: tuple[str, ...] = ()   # the fault counts as visible when one is abnormal
    symptom_timeout_s: int = 8 * 60
    restart_after: tuple[str, ...] = ()      # state the flag alone does not undo
    expect_service: str | None = None        # None: a false alarm
    accept_services: tuple[str, ...] = ()    # also counted right (e.g. the datastore behind it)
    expect_actions: tuple[str, ...] = ()     # right fixes; rollback_change targets the cause
    difficulty: str = "normal"
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def false_alarm(self) -> bool:
        return self.expect_service is None


CASES: tuple[Case, ...] = (
    # ---- false alarms ----
    Case("c01-false-alarm", "ALERT: checkout latency is high",
         "No fault: the shop is healthy and the alert is a false alarm.",
         tags=("false-alarm",)),
    Case("c02-false-alarm-unrelated-deploy", "ALERT: cart error rate is high",
         "No fault. A deploy of an unrelated service happened 10 minutes earlier; it changed "
         "nothing visible.",
         changes=(Change("currency", "currency v2.1 deployed", minutes_ago=10),),
         tags=("false-alarm", "decoy-change")),
    Case("c03-false-alarm-same-service-deploy", "ALERT: frontend latency is rising",
         "No fault. The alerting service itself was deployed a few minutes earlier, but its "
         "latency, errors and resources are normal.",
         changes=(Change("frontend", "frontend v5.1 deployed", minutes_ago=4),),
         difficulty="hard", tags=("false-alarm", "decoy-change")),

    # ---- faults with a matching change ----
    Case("c04-recommendation-memory-leak", "ALERT: frontend error rate is rising",
         "A recommendation deploy broke its cache: memory climbs to the limit and the "
         "container is OOM-killed and restarted.",
         flag=("recommendationCacheFailure", "on"),
         changes=(Change("recommendation", "recommendation v2.4 deployed", cause=True),),
         symptom_services=("recommendation",), symptom_timeout_s=12 * 60,
         restart_after=("recommendation",),
         expect_service="recommendation", expect_actions=("rollback_change",),
         tags=("memory", "restart")),
    Case("c05-ad-high-cpu", "ALERT: frontend latency is rising",
         "An ad deploy makes the ad service burn CPU (several cores) on every request.",
         flag=("adHighCpu", "on"),
         changes=(Change("ad", "ad service v1.8 deployed", cause=True),),
         symptom_services=("ad",),
         expect_service="ad", expect_actions=("rollback_change",), tags=("cpu",)),
    Case("c06-payment-failure", "ALERT: checkout error rate is high",
         "A payment config change makes every charge fail with an invalid-token error.",
         flag=("paymentFailure", "100%"),
         changes=(Change("payment", "payment config updated", "config", cause=True),),
         symptom_services=("payment", "checkout"),
         expect_service="payment", expect_actions=("rollback_change",), tags=("errors",)),
    Case("c07-payment-partial-failure-decoy", "ALERT: checkout error rate is high",
         "A payment config change makes half of the charges fail. A shipping deploy 40 "
         "minutes earlier is a decoy: it happened well before the errors started.",
         flag=("paymentFailure", "50%"),
         changes=(Change("shipping", "shipping v3.0 deployed", minutes_ago=40),
                  Change("payment", "payment config updated", "config", cause=True)),
         symptom_services=("payment", "checkout"),
         expect_service="payment", expect_actions=("rollback_change",),
         difficulty="hard", tags=("errors", "decoy-change", "partial")),
    Case("c08-ad-failure", "ALERT: frontend error rate is rising",
         "An ad deploy makes some ad requests fail.",
         flag=("adFailure", "on"),
         changes=(Change("ad", "ad service v1.9 deployed", cause=True),),
         symptom_services=("ad",),
         expect_service="ad", expect_actions=("rollback_change",), tags=("errors", "partial")),
    Case("c09-product-catalog-failure", "ALERT: frontend error rate is rising",
         "A product-catalog deploy makes requests for one product fail.",
         flag=("productCatalogFailure", "on"),
         changes=(Change("product-catalog", "product-catalog v3.2 deployed", cause=True),),
         symptom_services=("product-catalog",),
         expect_service="product-catalog", expect_actions=("rollback_change",),
         tags=("errors", "partial")),
    Case("c10-email-memory-leak", "ALERT: checkout latency is rising",
         "An email deploy leaks memory on every request: email's memory climbs toward its "
         "limit.",
         flag=("emailMemoryLeak", "100x"),
         changes=(Change("email", "email service v1.4 deployed", cause=True),),
         symptom_services=("email",), symptom_timeout_s=12 * 60, restart_after=("email",),
         expect_service="email", expect_actions=("rollback_change",), tags=("memory",)),
    Case("c11-cart-failure", "ALERT: checkout error rate is high",
         "A cart config change makes half of the cart requests fail.",
         flag=("cartFailure", "50%"),
         changes=(Change("cart", "cart config updated", "config", cause=True),),
         symptom_services=("cart",),
         expect_service="cart", expect_actions=("rollback_change",), tags=("errors", "partial")),
    Case("c12-product-catalog-lock-contention", "ALERT: frontend latency is rising",
         "A product-catalog deploy takes locks on its database: product-catalog requests "
         "wait on each other and get slow.",
         flag=("productCatalogLockContention", "on"),
         changes=(Change("product-catalog", "product-catalog v3.3 deployed", cause=True),),
         symptom_services=("product-catalog", "astronomy-db"),
         expect_service="product-catalog", accept_services=("astronomy-db",),
         expect_actions=("rollback_change",), difficulty="hard", tags=("latency",)),
    Case("c13-shipping-slowdown", "ALERT: checkout latency is rising",
         "A shipping deploy delays international shipping quotes by 10 seconds.",
         flag=("intlShippingSlowdown", "10sec"),
         changes=(Change("shipping", "shipping v3.1 deployed", cause=True),),
         symptom_services=("shipping",), symptom_timeout_s=15 * 60,
         expect_service="shipping", expect_actions=("rollback_change",), tags=("latency",)),
    Case("c14-valkey-memory-pressure", "ALERT: cart error rate is high",
         "A valkey-cart config change sets its memory limit below current use with no "
         "eviction, so cart writes fail with out-of-memory errors.",
         flag=("valkeyMemoryPressure", "on"),
         changes=(Change("valkey-cart", "valkey-cart config updated", "config", cause=True),),
         symptom_services=("cart", "valkey-cart"), restart_after=("valkey-cart", "cart"),
         expect_service="valkey-cart", accept_services=("cart",),
         expect_actions=("rollback_change",), difficulty="hard", tags=("errors", "datastore")),
    Case("c15-payment-unreachable", "ALERT: checkout error rate is high",
         "A checkout config change points checkout at a payment address that does not "
         "exist: every charge fails to connect. Payment itself is healthy.",
         flag=("paymentUnreachable", "on"),
         changes=(Change("checkout", "checkout config updated", "config", cause=True),),
         symptom_services=("checkout",),
         expect_service="checkout", expect_actions=("rollback_change",),
         difficulty="hard", tags=("errors", "misdirection")),

    # ---- a fault with no change to explain it ----
    Case("c16-ad-high-cpu-no-change", "ALERT: frontend latency is rising",
         "The ad service burns CPU on every request; nothing in the change log explains it.",
         flag=("adHighCpu", "on"),
         symptom_services=("ad",),
         expect_service="ad", expect_actions=("restart_service", "scale_service"),
         difficulty="hard", tags=("cpu", "no-change")),

    # ---- added later, to test a prompt change on incidents it was not written from ----
    # Defined, with their right answers, before any of them was replayed.
    Case("c17-recommendation-memory-leak-no-change", "ALERT: frontend error rate is rising",
         "The recommendation service leaks memory until its container is OOM-killed and "
         "restarted; nothing in the change log explains it.",
         flag=("recommendationCacheFailure", "on"),
         symptom_services=("recommendation",), symptom_timeout_s=12 * 60,
         restart_after=("recommendation",),
         expect_service="recommendation", expect_actions=("restart_service", "scale_service"),
         difficulty="hard", tags=("memory", "no-change")),
    Case("c18-payment-failure-no-change", "ALERT: checkout error rate is high",
         "Every charge fails in the payment service with an invalid-token error; nothing in "
         "the change log explains it.",
         flag=("paymentFailure", "100%"),
         symptom_services=("payment", "checkout"),
         # no change to undo, and a restart may not help: handing it to a person is right too
         expect_service="payment", expect_actions=("restart_service", "none"),
         difficulty="hard", tags=("errors", "no-change")),
    Case("c19-false-alarm-two-changes", "ALERT: recommendation latency is rising",
         "No fault. The alerting service had a config change an hour earlier and another "
         "service was deployed 5 minutes earlier; neither changed anything visible.",
         changes=(Change("recommendation", "recommendation config updated", "config",
                         minutes_ago=60),
                  Change("quote", "quote v1.6 deployed", minutes_ago=5)),
         difficulty="hard", tags=("false-alarm", "decoy-change")),

    # A fault nothing explains, found through an alert about something else.
    Case("c20-ad-gc-no-change", "ALERT: checkout latency is rising",
         "The ad service keeps running full garbage collections, which stall its requests; "
         "nothing in the change log explains it.",
         flag=("adManualGc", "on"),
         symptom_services=("ad",),
         expect_service="ad", expect_actions=("restart_service", "scale_service"),
         difficulty="hard", tags=("cpu", "no-change")),
    Case("c21-cart-failure-no-change", "ALERT: frontend latency is rising",
         "Some of the cart service's requests fail with errors of its own; nothing in the "
         "change log explains it.",
         flag=("cartFailure", "100%"),
         symptom_services=("cart",),
         expect_service="cart", expect_actions=("restart_service", "none"),
         difficulty="hard", tags=("errors", "partial", "no-change")),
)

BY_ID = {c.id: c for c in CASES}

-- What changed in the system, and when.
CREATE TABLE IF NOT EXISTS changes (
    id          BIGSERIAL PRIMARY KEY,
    changed_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    service     TEXT NOT NULL,
    kind        TEXT NOT NULL
                CHECK (kind IN ('deploy', 'config', 'restart', 'rollback', 'scale', 'other')),
    description TEXT NOT NULL,          -- realistic text the agent sees
    changed_by  TEXT NOT NULL,          -- e.g. deploy-bot, rishabh, ai-sre-agent
    hidden_ref  TEXT                    -- PRIVATE (e.g. flag name). Never returned to the agent.
);

CREATE INDEX IF NOT EXISTS changes_changed_at_idx ON changes (changed_at DESC);
-- Incident reports written by the agent (also created on first use by agent/report.py).
CREATE TABLE IF NOT EXISTS reports (
    id            BIGSERIAL PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    run_id        TEXT,
    alert         TEXT NOT NULL,
    title         TEXT NOT NULL,
    likely_cause  TEXT NOT NULL,
    service       TEXT,
    confidence    TEXT,
    evidence      JSONB NOT NULL DEFAULT '[]',
    timeline      JSONB NOT NULL DEFAULT '[]',
    action        TEXT,
    approver      TEXT,
    verification  TEXT,
    follow_ups    JSONB NOT NULL DEFAULT '[]',
    markdown_path TEXT
);

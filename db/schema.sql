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
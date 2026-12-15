-- 002_sessions.sql
-- 会话管理：会话元数据 + 消息缓冲；流程状态由 LangGraph checkpointer 管理。
-- 适用：PostgreSQL 13+
--
-- 使用前设置租户上下文：
--   SET app.tenant_id = 'hospital-a';
-- 所有表启用 RLS；未设置 tenant_id 时查询返回空（fail closed）。

BEGIN;

CREATE TABLE IF NOT EXISTS session (
    session_id      text PRIMARY KEY,
    tenant_id       text NOT NULL,
    patient_id      text,
    kind            text NOT NULL,              -- emr / qa
    owner           text NOT NULL,
    title           text,
    status          text NOT NULL,              -- active / waiting_review / completed / rejected / expired
    case_id         text NOT NULL,
    review_item_id  text,
    version         integer NOT NULL DEFAULT 1,
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now(),
    expires_at      timestamptz NOT NULL,
    deleted_at      timestamptz
);

CREATE INDEX IF NOT EXISTS idx_session_patient_status
    ON session (tenant_id, patient_id, status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_session_review_item
    ON session (tenant_id, review_item_id);

CREATE TABLE IF NOT EXISTS session_message (
    message_id      text PRIMARY KEY,
    tenant_id       text NOT NULL,
    session_id      text NOT NULL REFERENCES session(session_id) ON DELETE CASCADE,
    turn_index      integer NOT NULL,
    role            text NOT NULL,              -- doctor / assistant / system
    content         jsonb NOT NULL DEFAULT '{}'::jsonb,
    state_ref       jsonb,
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, session_id, turn_index)
);

CREATE INDEX IF NOT EXISTS idx_session_message_session
    ON session_message (tenant_id, session_id, turn_index);

DO $$
DECLARE
    table_name text;
BEGIN
    FOREACH table_name IN ARRAY ARRAY['session', 'session_message']
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', table_name);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', table_name);
        IF NOT EXISTS (
            SELECT 1 FROM pg_policies
            WHERE schemaname = current_schema()
              AND tablename = table_name
              AND policyname = 'tenant_isolation'
        ) THEN
            EXECUTE format(
                'CREATE POLICY tenant_isolation ON %I '
                'USING (tenant_id = current_setting(''app.tenant_id'', true))',
                table_name
            );
        END IF;
    END LOOP;
END
$$;

COMMIT;

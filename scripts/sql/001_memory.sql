-- 001_memory.sql
-- 生产级患者记忆：事件日志 + 当前态投影 + 冲突 + 访问审计
-- 适用：PostgreSQL 13+
--
-- 使用前设置租户上下文：
--   SET app.tenant_id = 'hospital-a';
-- 所有表启用 RLS；未设置 tenant_id 时查询返回空（fail closed）。

BEGIN;

CREATE TABLE IF NOT EXISTS memory_event (
    event_id        uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       text NOT NULL,
    patient_scope   text NOT NULL,
    category        text NOT NULL,
    action          text NOT NULL,      -- add / update / resolve / confirm / reject
    identity_key    text NOT NULL,
    payload         jsonb NOT NULL,
    source_case_id  text,
    actor           text NOT NULL,      -- system / doctor:<id>
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, patient_scope, source_case_id, category, identity_key, action)
);

CREATE TABLE IF NOT EXISTS memory_item (
    item_id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       text NOT NULL,
    patient_scope   text NOT NULL,
    category        text NOT NULL,
    identity_key    text NOT NULL,
    display_value   text NOT NULL,
    status          text NOT NULL DEFAULT 'active',
    confidence      numeric(3, 2),
    source_case_id  text,
    source_type     text NOT NULL DEFAULT 'auto_final',
    source_quote    text,
    first_seen_at   timestamptz NOT NULL,
    last_seen_at    timestamptz NOT NULL,
    valid_from      date,
    valid_to        date,
    version         integer NOT NULL DEFAULT 1,
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_memory_identity
    ON memory_item (tenant_id, patient_scope, category, identity_key)
    WHERE status <> 'resolved';

CREATE INDEX IF NOT EXISTS ix_memory_item_scope
    ON memory_item (tenant_id, patient_scope, status, last_seen_at DESC);

CREATE TABLE IF NOT EXISTS memory_case (
    tenant_id       text NOT NULL,
    patient_scope   text NOT NULL,
    case_id         text NOT NULL,
    seen_at         timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, patient_scope, case_id)
);

CREATE INDEX IF NOT EXISTS ix_memory_case_scope
    ON memory_case (tenant_id, patient_scope, seen_at DESC);

CREATE TABLE IF NOT EXISTS memory_conflict (
    conflict_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       text NOT NULL,
    patient_scope   text NOT NULL,
    item_id         uuid REFERENCES memory_item(item_id),
    category        text NOT NULL,
    existing_value  jsonb NOT NULL DEFAULT '{}'::jsonb,
    incoming_value  jsonb NOT NULL DEFAULT '{}'::jsonb,
    source_case_id  text,
    status          text NOT NULL DEFAULT 'pending',
    summary         text NOT NULL DEFAULT '',
    created_at      timestamptz NOT NULL DEFAULT now(),
    resolved_by     text,
    resolved_at     timestamptz
);

-- 兼容已建库：补充后续新增列
ALTER TABLE memory_conflict
    ADD COLUMN IF NOT EXISTS summary text NOT NULL DEFAULT '';

CREATE INDEX IF NOT EXISTS ix_memory_conflict_pending
    ON memory_conflict (tenant_id, patient_scope, status, created_at DESC);

CREATE TABLE IF NOT EXISTS memory_access_log (
    log_id          bigserial PRIMARY KEY,
    tenant_id       text NOT NULL,
    patient_scope   text NOT NULL,
    actor           text NOT NULL,
    action          text NOT NULL,      -- recall / write / resolve / export / delete
    item_id         uuid,
    purpose         text,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_memory_access_log_scope
    ON memory_access_log (tenant_id, patient_scope, created_at DESC);

-- 行级隔离：应用连接需先 SET app.tenant_id。
DO $$
DECLARE
    table_name text;
BEGIN
    FOREACH table_name IN ARRAY ARRAY[
        'memory_event', 'memory_item', 'memory_case',
        'memory_conflict', 'memory_access_log'
    ]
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

-- Extend the existing receipt family check for global configuration intent.
-- No additional table, mutable state or YAML payload is introduced.
ALTER TABLE mutation_receipts DROP CONSTRAINT mutation_receipts_family_check;
ALTER TABLE mutation_receipts ADD CONSTRAINT mutation_receipts_family_check CHECK (
CASE key_scope[1]
    WHEN 'audit'::text THEN ((owner_id IS NOT NULL) AND (audit_id IS NOT NULL) AND (project_id IS NULL) AND (key_scope = ARRAY['audit'::text, owner_id, operation]) AND (idempotency_key ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$'::text))
    WHEN 'eval'::text THEN ((owner_id IS NOT NULL) AND (project_id IS NOT NULL) AND (audit_id IS NULL) AND (key_scope = ARRAY['eval'::text, owner_id, project_id, resource_id, operation]))
    WHEN 'runtime-management'::text THEN ((owner_id IS NULL) AND (project_id IS NULL) AND (audit_id IS NULL) AND (key_scope = ARRAY['runtime-management'::text]) AND (idempotency_key ~ '^sha256:[0-9a-f]{64}$'::text))
    WHEN 'project'::text THEN ((owner_id IS NOT NULL) AND (project_id IS NOT NULL) AND (audit_id IS NULL) AND (key_scope = ARRAY['project'::text, owner_id, project_id, resource_id, operation]) AND (idempotency_key ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$'::text))
    WHEN 'configuration' THEN (owner_id IS NULL AND project_id IS NULL AND audit_id IS NULL AND key_scope = ARRAY['configuration'] AND operation = 'configuration.publish' AND resource_id = 'managed-catalog' AND response = convert_to('{}', 'UTF8') AND idempotency_key ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$')
    ELSE false
END);

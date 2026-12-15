-- A temporary binding has exactly one revision. Keep policy, closure and
-- acquisition on the same row lock as the existing exact-reference counter.
ALTER TABLE artifact_binding_revisions
 ADD COLUMN temporary boolean NOT NULL DEFAULT false,
 ADD COLUMN closed_at timestamptz,
 ADD CONSTRAINT artifact_temporary_shape CHECK (
   (NOT temporary AND closed_at IS NULL) OR
   (temporary AND scope_kind='run' AND (closed_at IS NULL OR (hold_count=0 AND isfinite(closed_at)))));
CREATE INDEX artifact_temporary_closed_idx ON artifact_binding_revisions
 (closed_at,scope_id,namespace,name) WHERE closed_at IS NOT NULL;
CREATE UNIQUE INDEX artifact_temporary_identity_idx ON artifact_binding_revisions
 (scope_id,namespace,name) WHERE temporary;

-- A deleted identity cannot be allocated again during the lifetime of this
-- Run. No revision, version, blob or consumer data survives in this registry.
CREATE TABLE artifact_retired_bindings (
 scope_kind text NOT NULL CHECK(scope_kind='run'),
 scope_id text NOT NULL,
 namespace text NOT NULL,
 name text NOT NULL,
 PRIMARY KEY(scope_kind,scope_id,namespace,name),
 FOREIGN KEY(scope_kind,scope_id) REFERENCES artifact_scopes(scope_kind,scope_id) ON DELETE CASCADE
);

CREATE FUNCTION contractor_guard_temporary_creation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 IF NEW.hold_count<>0 OR NEW.closed_at IS NOT NULL OR NOT EXISTS (
   SELECT 1 FROM artifact_bindings b JOIN artifact_binding_revisions r
     ON (r.scope_kind,r.scope_id,r.namespace,r.name,r.revision)=
        (b.scope_kind,b.scope_id,b.namespace,b.name,b.current_revision)
   WHERE (b.scope_kind,b.scope_id,b.namespace,b.name,b.current_revision)=
         (NEW.scope_kind,NEW.scope_id,NEW.namespace,NEW.name,NEW.revision)
     AND b.frozen AND b.retained_revisions=1 AND r.temporary AND r.hold_count>0
     AND NOT EXISTS (SELECT 1 FROM artifact_binding_revisions extra
      WHERE (extra.scope_kind,extra.scope_id,extra.namespace,extra.name)=
        (NEW.scope_kind,NEW.scope_id,NEW.namespace,NEW.name) AND extra.revision<>NEW.revision)
 ) THEN
   RAISE EXCEPTION 'temporary binding requires its first exact holder' USING ERRCODE='23514';
 END IF;
 RETURN NULL;
END $$;
CREATE CONSTRAINT TRIGGER artifact_temporary_creation AFTER INSERT ON artifact_binding_revisions
 DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (NEW.temporary)
 EXECUTE FUNCTION contractor_guard_temporary_creation();

-- Check winning inserts after conflict resolution. A concurrent retirement
-- which won the unique-key race is now visible. Check the statement as a set.
CREATE FUNCTION contractor_guard_retired_identity() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 IF EXISTS (SELECT 1 FROM inserted i JOIN artifact_retired_bindings t
     USING(scope_kind,scope_id,namespace,name) WHERE i.scope_kind='run') THEN
   RAISE EXCEPTION 'retired artifact identity' USING ERRCODE='23505', CONSTRAINT='artifact_retired_identity';
 END IF;
 IF EXISTS (SELECT 1 FROM inserted i JOIN artifact_binding_revisions t
     USING(scope_kind,scope_id,namespace,name) WHERE i.scope_kind='run' AND t.temporary AND i.revision<>t.revision) THEN
   RAISE EXCEPTION 'temporary artifact cannot have history' USING ERRCODE='23514';
 END IF;
 RETURN NULL;
END $$;
CREATE TRIGGER artifact_retired_identity AFTER INSERT ON artifact_binding_revisions
 REFERENCING NEW TABLE AS inserted FOR EACH STATEMENT EXECUTE FUNCTION contractor_guard_retired_identity();

CREATE FUNCTION contractor_close_temporary_revision() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 IF NEW.temporary IS DISTINCT FROM OLD.temporary OR NEW.closed_at IS DISTINCT FROM OLD.closed_at THEN
   RAISE EXCEPTION 'immutable artifact policy' USING ERRCODE='23514';
 END IF;
 IF OLD.closed_at IS NOT NULL THEN
   RAISE EXCEPTION 'closed artifact' USING ERRCODE='23503', CONSTRAINT='artifact_exact_hold';
 END IF;
 IF OLD.temporary AND OLD.hold_count>0 AND NEW.hold_count=0 THEN
   NEW.closed_at:=clock_timestamp();
 END IF;
 RETURN NEW;
END $$;
CREATE TRIGGER artifact_temporary_close BEFORE UPDATE OF temporary,closed_at,hold_count ON artifact_binding_revisions
 FOR EACH ROW WHEN (OLD.temporary OR NEW.temporary OR NEW.closed_at IS NOT NULL)
 EXECUTE FUNCTION contractor_close_temporary_revision();

-- Require the exact closed current revision, then leave the normal historical
-- deletion guard to recheck the hold and absence of the current pointer.
CREATE FUNCTION contractor_retire_temporary_binding() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 IF contractor_lifecycle_purge_enabled() THEN RETURN OLD; END IF;
 IF NOT contractor_artifact_retention_enabled() OR NOT OLD.frozen OR OLD.retained_revisions<>1
 OR NOT EXISTS (
   SELECT 1 FROM artifact_binding_revisions r
   WHERE (r.scope_kind,r.scope_id,r.namespace,r.name,r.revision)=
         (OLD.scope_kind,OLD.scope_id,OLD.namespace,OLD.name,OLD.current_revision)
     AND r.temporary AND r.closed_at IS NOT NULL AND r.hold_count=0 FOR UPDATE
 ) THEN
   RAISE EXCEPTION 'protected artifact binding' USING ERRCODE='23514';
 END IF;
 INSERT INTO artifact_retired_bindings VALUES (OLD.scope_kind,OLD.scope_id,OLD.namespace,OLD.name);
 RETURN OLD;
END $$;
CREATE TRIGGER artifact_temporary_retire BEFORE DELETE ON artifact_bindings
 FOR EACH ROW WHEN (OLD.scope_kind='run') EXECUTE FUNCTION contractor_retire_temporary_binding();

CREATE FUNCTION contractor_require_temporary_removal() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 IF EXISTS (SELECT 1 FROM artifact_binding_revisions r
   WHERE (r.scope_kind,r.scope_id,r.namespace,r.name)=
         (NEW.scope_kind,NEW.scope_id,NEW.namespace,NEW.name)) THEN
   RAISE EXCEPTION 'retired binding still has revisions' USING ERRCODE='23514';
 END IF;
 RETURN NULL;
END $$;
CREATE CONSTRAINT TRIGGER artifact_temporary_removed AFTER INSERT ON artifact_retired_bindings
 DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION contractor_require_temporary_removal();
CREATE TRIGGER artifact_retired_immutable BEFORE UPDATE OR DELETE ON artifact_retired_bindings
 FOR EACH ROW EXECUTE FUNCTION contractor_protect_artifact_immutable();

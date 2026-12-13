package evalstore

// SQL statements for inventory_pages.go.

// The run and terminal shape constraints require a collected child without
// a Run to be a final submission failure. The other three phases are exactly
// the reconciliation index predicate. Run deletion stamps the association
// atomically, backed by contractor_require_matching_audit_run. Both existence
// checks bind to the owned Audit and share the parent's statement snapshot.
const inventoryPageMemberSQL = inventoryMemberFields + `,
    EXISTS (SELECT 1 FROM audit_executions x WHERE x.audit_id = a.audit_id
            AND x.state IN ('intent','submitted','collecting')),
    EXISTS (SELECT 1 FROM audit_executions x WHERE x.audit_id = a.audit_id
            AND x.run_id IS NOT NULL AND x.run_deleted_at IS NOT NULL)
` + inventoryMemberFrom

// inventoryPageAuditExecutionsSQL returns a keyset page of the owner's Audit $2
// child executions ordered by execution_id, after the execution ID $3 (empty
// for the first child), limited to $4. Comparing the bare execution ID lets
// the scan start at $3 in an index led by execution_id instead of reading
// every earlier execution. Rows carry the child Run ID, Workflow alias, common
// Task iteration (NULL for mixed or absent members), Run state and existence,
// and terminal outcome. Used by Store.InventoryPage.
const inventoryPageAuditExecutionsSQL = inventoryChildren + `WHERE a.owner_id = $1
    AND x.audit_id = $2
    AND x.execution_id > $3
ORDER BY x.execution_id
LIMIT $4
`

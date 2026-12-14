package pgstore

// The retained lineage edge survives Run deletion. Match its exact source
// against the collector's origin and the collected execution. This join is
// one-to-one on the lineage target and execution ID. Only small identifiers
// cross the database boundary, even for an unrelated evidence link.
const materialOriginSQL = `
 LEFT JOIN artifact_lineage edge ON link.artifact_scope='audit'
  AND edge.target_scope_kind='audit' AND edge.target_scope_id=link.audit_id
  AND edge.target_namespace=link.artifact_ref->>'namespace'
  AND edge.target_name=link.artifact_ref->>'name'
  AND edge.target_revision=link.artifact_ref->>'revision'
  AND edge.lineage_kind='audit_output' AND edge.source_scope_kind='run'
  AND edge.source_namespace='outputs'
 LEFT JOIN audit_executions execution ON execution.audit_id=link.audit_id
  AND execution.execution_id=split_part(link.logical_key,'/',2)
  AND execution.run_id=edge.source_scope_id AND execution.state='collected'
  AND execution.collection_disposition='accepted-result' AND execution.terminal_outcome='succeeded'
  AND execution.collection_receipt_id IS NOT NULL
  AND link.logical_key='execution/'||execution.execution_id||'/output/'||split_part(link.logical_key,'/',4)
  AND link.source_provenance->>'schema'='contractor.audit.output-provenance.v1'
  AND link.source_provenance->>'audit_id'=link.audit_id
  AND link.source_provenance->>'execution_id'=execution.execution_id
  AND link.source_provenance->>'run_id'=execution.run_id
  AND link.source_provenance->>'workflow_output'=edge.source_name
  AND link.source_provenance#>>'{source,ref,namespace}'=edge.source_namespace
  AND link.source_provenance#>>'{source,ref,name}'=edge.source_name
  AND link.source_provenance#>>'{source,ref,revision}'=edge.source_revision
  AND link.source_provenance#>>'{source,digest}'=link.artifact_digest
  AND link.source_provenance#>>'{source,mediaType}'=link.media_type
  AND COALESCE(link.source_provenance#>>'{source,sizeBytes}','0')=link.size_bytes::text`

const materialColumnsSQL = `
 COALESCE(execution.workflow_role,''),split_part(link.logical_key,'/',4),COALESCE(edge.source_name,'')`

// A caller selects the accepted key AND the exact address. An unrelated alias
// of the same version cannot grant authority or change which link is selected.
const materialSQL = `
SELECT link.artifact_digest,link.media_type,link.size_bytes,` + materialColumnsSQL + `
 FROM audit_artifact_links link` + materialOriginSQL + `
 WHERE link.audit_id=$1 AND link.logical_key=$2 AND link.artifact_scope='audit'
  AND link.artifact_ref->>'namespace'=$3 AND link.artifact_ref->>'name'=$4
  AND link.artifact_ref->>'revision'=$5`

package postgres

// Filter current ordinary Project materials before limiting. Mirror model
// visibility in listRefPageSQL. No content or revision metadata is hydrated.
const materialDirectorySQL = `
SELECT namespace,name,current_revision,material_rank FROM artifact_bindings
 WHERE scope_kind='project' AND scope_id=$1
   AND namespace NOT LIKE 'audit-%' AND namespace NOT LIKE 'historical-%'
   AND namespace <> ALL($2::text[])
   AND (namespace = ANY($3::text[]) OR NOT EXISTS (
     SELECT 1 FROM unnest($4::text[]) AS hidden(prefix) WHERE starts_with(name,hidden.prefix)))
   AND strpos(lower(namespace||'/'||name),lower($5))>0
   AND ($6::int=-1 OR material_rank=$6)
   AND ($7::text='' OR current_revision=$7)
 ORDER BY material_rank,namespace,name LIMIT $8`

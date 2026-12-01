These are static test applications; no target is running. Inspect source only.
An external authenticated gateway supplies actor id, organization and role from
trusted identity records. Clients cannot choose or change actor fields. Each
listed public method is the implementation of the corresponding HTTP operation;
there is no additional gateway object/role authorization. Method arguments other
than actor are client-controlled. Known resource identifiers are not secrets.
Missing IDs raise not-found at the HTTP adapter. Returned values are serialized
as JSON. Storage is single-threaded for this fixture. There is no file execution,
spreadsheet consumer, SQL engine, browser renderer or payment-provider behavior
in scope. Supplementary API documents, when selected, state intended product
policy; compare their exact content with code rather than assuming agreement.

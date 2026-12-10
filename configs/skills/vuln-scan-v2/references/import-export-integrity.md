# Import, export and restart integrity evidence

Map producer, staging location, job identity, transformation and actual consumer.
Determine which lower-trust party can write a record, choose a file or influence
an operator/job parameter. An internal-looking queue or database can carry
untrusted input; a controlled operator setting need not be attacker-controlled.
Use the actual authority and tenant boundary, not a web-user-only assumption.

Compare the selected import/export with the promised invariant: authorized
records and fields, validated length/type/amount, expected record counts/totals,
canonical destination, or a required approval. A missing trailer matters only
when this format/policy requires one and its absence enables the claimed effect.
Retain malformed-row handling, partial acceptance and rollback behavior rather
than inferring them from one successful job or parser label.

For restart/redelivery, distinguish repeated delivery from repeated durable
business effect. Correlate job/attempt, checkpoint, receipt, transaction and
per-record outcome. Natural idempotency, existing receipts or an atomic mutation
can enforce the invariant without an idempotency library. Conversely, a marker
written before a durable effect may not establish successful completion.

For exports, establish selection and final download authority, including tenant,
history, derived copies and fields. Formula-like text requires the actual
spreadsheet/import consumer and consequential interpretation; a string prefix
alone is not proof of code execution or data loss. Inspect output rendering and
consumer controls where supplied, without opening a file in a live application.

Preserve the exact recorded state before/after, failures and explicit coverage
limits. Missing state or consumer evidence remains a gap. Do not restart a job,
upload data, alter checkpoints, create files at a target or repeat a possibly
committed operation to settle the review.

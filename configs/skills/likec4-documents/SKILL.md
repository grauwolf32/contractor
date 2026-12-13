---
name: likec4-documents
description: Build useful connected LikeC4 views from source and verify the direction of interactions.
---

# From implementation to reader-visible views

Write specification, model and views blocks. Declare each element kind before use.
Use stable identifiers with a quoted title. Nest internal components inside their
owning system. Use fully qualified names when referring across scopes. Group
handlers in a component unless they run in independently deployed processes.

Use directional relations justified by implementation evidence. Split reads and
writes if the handlers call different dependencies. Cite relative source lines in
descriptions. Do not attach a downstream dependency to every operation merely
because the application uses it somewhere.

A minimal shape for a relationship and a view is

```likec4
specification {
  element actor
  element system
}
model {
  reader = actor "Reader"
  library = system "Library"
  reader -> library "Reads catalogue"
}
views {
  view overview {
    include *
  }
}
```

Check what the view includes after compilation. A detail view needs visible
participants and relationships. A wildcard at one level can leave only the parent
visible. Include the actual communicating nodes and edges explicitly when needed.
Fix hierarchy before widening a selector.

For a dynamic view write each interaction from its actual sender to its recipient.
A request from caller to service uses caller -> service. A reply uses service ->
caller. Never write service <- caller for that reply. The service translates data
into application status codes. The database supplies a value or absence. Verify
that each reply points to the original caller. Omit the dynamic view if only the
static dependency is known. A clean CLI result cannot certify business meaning.

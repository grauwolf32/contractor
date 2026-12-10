---
description: Sink catalogue and per-sink vulnerability checklist for the trace skill. Walk the matching row when a sink is reached on the traced path. Reaching a sink alone is NOT a vulnerability.
---

# Sinks Catalogue & Per-Sink Vulnerability Checklist

Label a sink ONLY when the function directly performs it or clearly wraps
it. Do not infer sinks from name alone.

## Allowed sink labels

  filesystem.read | filesystem.write | filesystem.delete | filesystem.path.join
  db.query | db.exec | db.query.raw | db.exec.raw | db.orm.bulk
  shell.exec | shell.exec.args | process.env.write
  http.request | http.redirect | http.response.header |
    dns.lookup | socket.connect | smtp.send
  template.render | template.render.raw | html.render | pdf.render
  parser.process | parser.yaml.unsafe | parser.pickle |
    parser.xml | parser.xml.unsafe |
    serializer.encode | serializer.decode
  cache.read | cache.write | queue.publish | queue.consume
  crypto.key.derive | crypto.random.seed | crypto.sign | secret.log
  auth.token.create | auth.token.verify | authz.policy.eval |
    auth.password.check | auth.password.hash
  reflect.eval | reflect.import | reflect.attr | reflect.proto
  log.write | metric.record | audit.write
  cookie.set
  ldap.query | nosql.query | xpath.query


## Label the actual operation

A sink label describes inspected behavior, not a vulnerability verdict. Follow
actual caller/argument transfer and identify the consumer. A name, type, graph
edge or unread helper is insufficient; a shown constant stub does not execute
the operation its name suggests. Preserve an unresolved premise outside native
annotations instead of inventing a sink. Use the existing exact labels only.

## Input influence and final interpretation

For files, queries, commands and redirects, identify the consequential property:
selected resource, structural query fragment, executable/argument semantics or
navigation target. Driver-bound data is different from SQL structure. Shell-free
argument arrays prevent shell interpretation, but the invoked program can still
interpret arguments; assess that actual boundary without automatically calling
it command execution or automatically declaring it safe.

For filesystem operations, compare canonical destination and actual confinement
under the relevant platform/consumer semantics. A string prefix, basename,
extension or media-type label alone is not a universal containment rule. For an
upload, establish how the resulting file is stored, served or executed and what
policy it violates, rather than reporting any missing extension list.

For outbound requests, establish an actual operation and the controlled
destination property. A trusted fixed destination and a request-influenced path
are different from control of host/scheme/port. Inspect effective destination,
redirect and egress policy where supplied. Unseen resolution or client behavior
leaves a gap; this catalog supplies neither a bypass string nor a network client.

## Transformations and renderers

Trace the actual final structure and context. Concatenation, encoding, decoding
or reassembly can preserve, narrow or defeat an earlier guard. Do not assume
any transformation universally makes a value safe or universally invalidates a
check. Validation must precede and protect the relevant use on this path.

Separate template program/source from data supplied to a precompiled template.
Inspect actual HTML, attribute, URL, script or style context and effective
escaping. Reflected or stored text alone is not execution. A remote renderer,
parser or deserializer needs its actual behavior, version/configuration and
permitted input classes; a familiar factory name alone is not RCE or XXE.

For dynamic code/object operations, establish what lower-trust influence can
change and the meaningful authority gained. Intended execution within the
caller's existing authority is not itself a boundary violation. For prototype
state, require the relevant write and a reachable consequential consumer; an
assignment or parse call alone does not establish a gadget/effect.

## Credentials, policy and exposure

Assess token creation/validation under the actual component role and profile.
A decoded payload is not verified identity, but an optional claim is not
universally mandatory. State which trust binding is required and whether the
actual verifier enforces it. A token issuer's code alone cannot establish that
all consumers accept an invalid credential.

For password storage, randomness and keys, identify the actual security use,
protected value and consequence. An example literal, non-security checksum or
constant used only in an isolated fixture is not automatically credential
compromise. Retain secret values in their protected owner.

For authorization, identify the accepted actor, actual object/action and
applicable owner/tenant/role rule. Authentication and structural validation are
not interchangeable with permission. A shared inspected guard can protect many
callers; a missing handler-local check does not by itself establish a bypass.

For response/log/storage/cookie claims, establish actual protected content,
recipient, browser/consumer policy and security consequence. Whole-object
serialization, different sibling projections or a missing cookie flag is a
candidate, not an automatic leak or session theft. Preserve meaningful guards,
redaction and incomplete observations. Publish only through the caller's native
evidence/finding/result contract, without fixed severity or finding quotas.

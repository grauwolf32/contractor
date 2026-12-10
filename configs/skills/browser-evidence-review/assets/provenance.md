# Provenance and review boundary

Prepared independently for Contractor on 2026-12-11, under Apache-2.0.
This package is a new browser-evidence method requested by the user, rather
than an imported Decepticon browser automation bundle. The existing native
Artifact, collection, protected-credential and reporting owners remain exact.

Primary references consulted for browser semantics:

- HTML origins: https://html.spec.whatwg.org/multipage/browsers.html#origin
- Fetch/CORS: https://fetch.spec.whatwg.org/#http-cors-protocol
- Cookie visibility and transmission: https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Cookies

New guidance separates capture provenance, context identity, client disclosure
and server effects. No standard text/code, executable examples, selectors,
browser driver, external dependency or capture automation is copied. Source
links attribute facts; they are not instructions to fetch or run content.
No fixture identities, expected answers or private rubrics enter the package.
Package/disclosure checks establish integration, not semantic model quality.

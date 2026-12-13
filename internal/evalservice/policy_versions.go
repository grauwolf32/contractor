package evalservice

// These pins identify the built-in policies' behavior. The V1 pins match the
// policies shipped before explicit versions were added. Change a pin only when
// its behavior changes intentionally; source edits, comments, and refactors
// must not invalidate existing Experiments.
const (
	humanPolicyV1SHA256 = "sha256:25740d3d9f24f4894b4f44d4e90585df006712bc84017be40114c6c1fea6d8c1"
	// Version 2 replaces retired evidence/coverage/check-results schemas with
	// common result/conclusions validation. Digest: native_checks.go + auditcontract/codec.go at cutover.
	nativePolicyV2SHA256 = "sha256:8694fa9204632b1ad79072d685d20c6e14cbcfcda21179ce013f14d0a728b17e"

	// Version 6 validates full reports and counts missing started Planners.
	// Its fixed digest hashes output_collection.go, usage_collection.go
	// and evaldomain/usage.go, concatenated at cutover. Version 5 added
	// direct partial usage, version 4 added separate summarizer usage.
	normalizerID       = "contractor-output@6"
	normalizerV6SHA256 = "sha256:9cbaaf9107f39b8acbc4c55a22d1185553ce1b258804513d2dd8d0ae106f648f"
)

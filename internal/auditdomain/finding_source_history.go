package auditdomain

import (
	"crypto/sha256"
	"encoding/base64"
	"strings"
)

const FindingSourceHistorySchema = "contractor.finding.source-history.v1"

// FindingSourceHistoryPrefix keeps each source's original history identities
// and bytewise cursor order across the storage conversion.
func FindingSourceHistoryPrefix(receiptID string) string {
	digest := sha256.Sum256([]byte(receiptID))
	return "s." + base64.RawURLEncoding.EncodeToString(digest[:]) + "."
}

// FindingSourceHistoryName reuses a source operation's existing stable ID.
// One source delivery never gains another append identity.
func FindingSourceHistoryName(receiptID, kind, recordID string) string {
	digest := sha256.Sum256([]byte(recordID))
	return FindingSourceHistoryPrefix(receiptID) + kind + "." + base64.RawURLEncoding.EncodeToString(digest[:])
}

// A Run and submission together identify one accepted source result.
func findingCheckHistoryPrefix(receiptID, runID string) string {
	return FindingSourceHistoryPrefix(receiptID) + "check-" + strings.TrimPrefix(DigestBytes([]byte(runID)), "sha256:")[:33] + "."
}

func FindingCheckHistoryName(receiptID, runID, key string) string {
	return findingCheckHistoryPrefix(receiptID, runID) + strings.TrimPrefix(DigestBytes([]byte(key)), "sha256:")[:40]
}

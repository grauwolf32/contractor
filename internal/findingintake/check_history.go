package findingintake

import "github.com/grauwolf32/contractor/internal/auditstore"

// CheckResultLink is the ordinary immutable acknowledgement shared by check
// acceptance and explicit baseline selection. Its Artifact binding is the receipt.
type CheckResultLink struct {
	Schema      string                  `json:"schema"`
	ReceiptID   string                  `json:"receiptId"`
	Kind        string                  `json:"kind"`
	RunID       string                  `json:"runId"`
	Link        auditstore.ArtifactLink `json:"link"`
	SourceCount int                     `json:"sourceCount"`
	SourceBytes int64                   `json:"sourceBytes"`
}

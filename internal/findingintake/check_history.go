package findingintake

import "github.com/grauwolf32/contractor/internal/auditstore"

// CheckResultLink is the ordinary immutable acknowledgement shared by check
// acceptance and explicit baseline selection. Its Artifact binding is the receipt.
type CheckResultLink struct {
	Schema      string                  `json:"schema" strictjson:"required"`
	ReceiptID   string                  `json:"receiptId" strictjson:"required"`
	Kind        string                  `json:"kind" strictjson:"required"`
	RunID       string                  `json:"runId" strictjson:"required"`
	Link        auditstore.ArtifactLink `json:"link" strictjson:"required"`
	SourceCount int                     `json:"sourceCount" strictjson:"required"`
	SourceBytes int64                   `json:"sourceBytes" strictjson:"required"`
}

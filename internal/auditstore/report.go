package auditstore

const (
	// FindingExportPrefix reserves exact links served only through the group
	// reader, which checks all three parts together.
	FindingExportPrefix     = "finding-export/"
	ReportSchema            = "contractor.audit.report.v3"
	MaxReportMachineBytes   = 64 << 20
	ReportMachineLogicalKey = "report/machine"
	ReportSummaryLogicalKey = "report/summary"
)

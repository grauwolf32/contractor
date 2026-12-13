package auditstore

const (
	ReportSchema            = "contractor.audit.report.v3"
	MaxReportMachineBytes   = 64 << 20
	ReportMachineLogicalKey = "report/machine"
	ReportSummaryLogicalKey = "report/summary"
)

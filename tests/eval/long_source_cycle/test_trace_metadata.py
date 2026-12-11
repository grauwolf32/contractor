import unittest

from trace_metadata import metadata


def span(name, start, end, **attributes):
    return {"name": name, "startTimeUnixNano": str(start), "endTimeUnixNano": str(end),
            "attributes": [{"key": key, "value": {"stringValue": value}} for key, value in attributes.items()]}


class CheckpointEvidenceTests(unittest.TestCase):
    def test_selected_alias_and_committed_operation_work_without_phase_attribute(self):
        rows = [span("contractor.worker.tool", 10, 30, **{"operation.kind": "context_compaction", "outcome": "succeeded"}),
                span("contractor.worker.model", 15, 25, **{"model.alias": "same-qwen/compactor", "outcome": "succeeded"}),
                span("contractor.worker.tool", 40, 45, **{"tool.name": "submit_result", "outcome": "succeeded"})]
        result = metadata(rows, main_aliases={"same-qwen/main"}, compactor_aliases={"same-qwen/compactor"}, submission_tools={"submit_result"})
        self.assertEqual(result["committedBeforeSubmission"], 1)
        self.assertEqual(result["compactorAliases"], ["same-qwen/compactor"])
        self.assertEqual(result["unknownModelAliases"], [])

    def test_successful_compactor_call_does_not_prove_checkpoint_commit(self):
        rows = [span("contractor.worker.tool", 10, 30, **{"operation.kind": "context_compaction", "outcome": "failed"}),
                span("contractor.worker.model", 15, 25, **{"model.alias": "qwen", "outcome": "succeeded"}),
                span("contractor.worker.tool", 40, 45, **{"tool.name": "submit_result", "outcome": "succeeded"})]
        result = metadata(rows, main_aliases={"qwen"}, compactor_aliases={"qwen"}, submission_tools={"submit_result"})
        self.assertEqual(result["compactorModelCalls"], 1)
        self.assertEqual(result["committedBeforeSubmission"], 0)

    def test_later_checkpoint_does_not_change_earlier_judgment_exposure(self):
        rows = [span("contractor.worker.tool", 10, 15, **{"tool.name": "submit_result", "outcome": "succeeded"}),
                span("contractor.worker.tool", 20, 40, **{"operation.kind": "context_compaction", "outcome": "succeeded"}),
                span("contractor.worker.model", 25, 35, **{"model.alias": "other-model", "outcome": "succeeded"})]
        result = metadata(rows, main_aliases={"qwen"}, compactor_aliases={"qwen"}, submission_tools={"submit_result"})
        self.assertEqual(result["committedCheckpoints"], 1)
        self.assertEqual(result["committedBeforeSubmission"], 0)
        self.assertEqual(result["unknownModelAliases"], ["other-model"])

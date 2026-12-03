import json
import unittest

import graph_observations as g


def span(tool, start, end, inputs, outputs, ok=True):
    a = {'tool.name': tool, 'contractor.input': json.dumps(inputs), 'contractor.output': json.dumps(outputs)}
    return {'name': 'contractor.worker.tool', 'startTimeUnixNano': str(start), 'endTimeUnixNano': str(end), 'status': {'code': 'STATUS_CODE_OK' if ok else 'STATUS_CODE_ERROR'}, 'attributes': [{'key': k, 'value': {'stringValue': v}} for k, v in a.items()]}


class GraphObservations(unittest.TestCase):
    def test_only_previously_completed_returned_handles_count(self):
        rows = [span('find_symbol', 1, 5, {'name': 'entry'}, {'symbols': [{'id': 'opaque-a'}]}), span('find_callees', 6, 9, {'symbol_id': 'opaque-a'}, {'symbols': []}), span('find_callers', 2, 4, {'symbol_id': 'opaque-a'}, {}, False), span('paths_between', 10, 12, {'source_id': 'invented', 'target_id': 'opaque-a'}, {}, False)]
        result = g.observe(rows, native_delivery_verified=True)
        self.assertEqual(result['previouslyReturnedCount'], 2)
        self.assertEqual(result['unseenCount'], 2)
        self.assertEqual(result['navigationAttempts'], 3)
        self.assertNotIn('opaque-a', json.dumps(result))

    def test_unavailable_capture_never_means_zero_graph_activation(self):
        row = span('find_callers', 1, 2, {}, {})
        row['attributes'] = row['attributes'][:1]
        result = g.observe([row], native_delivery_verified=False)
        self.assertEqual(result['graphCallsObserved'], 1)
        self.assertEqual(result['coverage'], 'partial/unavailable')
        self.assertEqual(result['handleTransfers'], [])

    def test_tool_page_truncation_is_not_missing_telemetry_payload(self):
        rows = [span('find_symbol', 1, 2, {'query': 'entry'},
                     {'items': [{'symbol_id': 'opaque-a'}], 'truncated': True}),
                span('find_callers', 3, 4, {'symbol_id': 'opaque-a'}, {})]
        result = g.observe(rows, native_delivery_verified=True)
        self.assertEqual(result['coverage'], 'observed')
        self.assertEqual(result['previouslyReturnedCount'], 1)
        rows[0]['attributes'][2]['value']['stringValue'] = json.dumps(
            {'truncated': True, 'preview': 'bounded content'})
        result = g.observe(rows, native_delivery_verified=True)
        self.assertEqual(result['coverage'], 'partial/unavailable')


if __name__ == '__main__':
    unittest.main()

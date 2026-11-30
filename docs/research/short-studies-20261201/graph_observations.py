"""Bounded attributed graph-handle observations; no inference from missing payloads."""

from __future__ import annotations

import hashlib
import json

GRAPH = {'graph_summary', 'find_symbol', 'find_callers', 'find_callees', 'paths_between', 'entrypoint_paths_to', 'attack_surface', 'list_symbols', 'search_def'}
NAVIGATION = {'find_callers', 'find_callees', 'paths_between', 'entrypoint_paths_to'}


def attributes(span):
    return {v['key']: next(iter(v['value'].values())) for v in span.get('attributes', [])}


def handles(value, *, returned=False):
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            selected = key in {'symbol_id', 'source_id', 'target_id', 'symbolId', 'sourceId', 'targetId'} or key.endswith('_symbol_id') or returned and key == 'id'
            if selected and isinstance(item, str):
                found.add(item)
            elif isinstance(item, (dict, list)):
                found |= handles(item, returned=returned)
    elif isinstance(value, list):
        for item in value:
            found |= handles(item, returned=returned)
    return found


def observe(spans, *, native_delivery_verified):
    calls = []
    for span in spans:
        if span.get('name') != 'contractor.worker.tool':
            continue
        a = attributes(span)
        if a.get('tool.name') not in GRAPH:
            continue
        inputs, outputs = None, None
        try:
            inputs = json.loads(a['contractor.input'])
            outputs = json.loads(a['contractor.output'])
            if any(isinstance(v, dict) and set(v) == {'truncated', 'preview'} and v.get('truncated') is True for v in [inputs, outputs]):
                inputs, outputs = None, None
        except (KeyError, ValueError, TypeError):
            pass
        calls.append({'name': a['tool.name'], 'start': int(span['startTimeUnixNano']), 'end': int(span['endTimeUnixNano']), 'ok': span.get('status', {}).get('code') == 'STATUS_CODE_OK', 'input': inputs, 'output': outputs})
    checks = []
    for call in calls:
        if call['input'] is None:
            continue
        seen = set()
        for previous in calls:
            if previous['end'] <= call['start'] and previous['ok'] and previous['output'] is not None:
                seen |= handles(previous['output'], returned=True)
        for handle in handles(call['input']):
            checks.append({'tool': call['name'], 'handleSHA256': hashlib.sha256(handle.encode()).hexdigest(), 'previouslyReturned': handle in seen, 'callSucceeded': call['ok']})
    payload_complete = bool(calls) and all(c['input'] is not None and c['output'] is not None for c in calls)
    return {'nativeDeliveryVerified': native_delivery_verified, 'graphCallsObserved': len(calls), 'graphCallsSucceeded': sum(c['ok'] for c in calls), 'navigationAttempts': sum(c['name'] in NAVIGATION for c in calls), 'navigationSucceeded': sum(c['name'] in NAVIGATION and c['ok'] for c in calls), 'handlePayloadsComplete': payload_complete, 'handleTransfers': checks, 'previouslyReturnedCount': sum(c['previouslyReturned'] for c in checks), 'unseenCount': sum(not c['previouslyReturned'] for c in checks), 'coverage': 'observed' if native_delivery_verified and payload_complete else 'partial/unavailable', 'missingPayloadIsNotNoToolUse': True}

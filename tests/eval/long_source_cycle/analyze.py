"""Offline exact accounting and arm-blinded source-review packets; no truth grader."""
import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
from trace_metadata import metadata

_SELECTOR_SPEC = importlib.util.spec_from_file_location('narrow_audit_read_selector', ROOT / 'tests/eval/narrow_audit_pilot/analyze.py')
_SELECTOR_MODULE = importlib.util.module_from_spec(_SELECTOR_SPEC)
_SELECTOR_SPEC.loader.exec_module(_SELECTOR_MODULE)
selector = _SELECTOR_MODULE.selector


def load(path):
    if path.stat().st_size > 64 << 20:
        raise ValueError('Evidence file bound')
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(raw):
    return 'sha256:' + hashlib.sha256(raw).hexdigest()


def attributes(items):
    from trace_metadata import attributes as decode
    return decode({'attributes': items})


def spans_for(trace_root, run):
    run_id = run['runId']
    if Path(run_id).name != run_id or '/' in run_id or '\\' in run_id:
        raise ValueError('Run path identity')
    paths = sorted((trace_root / 'traces' / run_id).glob('*.json'))
    if len(paths) > 4096 or sum(p.stat().st_size for p in paths) > 128 << 20:
        raise ValueError('Trace inventory bound')
    stages = {s['stageExecutionId'] for s in run['attempts']}
    unique = {}
    for path in paths:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != path.stem:
            raise ValueError('Trace file digest')
        for resource in json.loads(raw).get('resourceSpans', []):
            labels = attributes(resource['resource']['attributes'])
            if labels.get('contractor.run.id') != run_id or labels.get('contractor.stage_execution.id') not in stages:
                raise ValueError('Foreign trace attribution')
            for scope in resource.get('scopeSpans', []):
                for span in scope.get('spans', []):
                    key = (span['traceId'], span['spanId'])
                    if key in unique and unique[key] != span:
                        raise ValueError('Conflicting span')
                    unique[key] = span
                    if len(unique) > 4096:
                        raise ValueError('Trace span bound')
    return list(unique.values())


def analyze(evidence, output):
    protocol = load(evidence / 'protocol.json')
    members = load(evidence / 'finished/members.json')
    traces = {r['runId']: r for r in load(evidence / 'trace-analysis.json')['records']}
    trace_root = Path(load(evidence / 'stand-preflight.json')['traceEvidenceRoot'])
    selected = next(m for m in protocol['modelSettings']['models'] if m['id'] == protocol['modelSettings']['selection']['defaultModel'])
    prefix = selected['upstreamModel'] + '@' + selected['digest'].split(':')[1][:16] + '/'
    expected_refs = {role: selected['policies'][role] for role in ('worker', 'audit_completion_worker')}
    expected_source = protocol['inputs']
    rows, packets, mapping = [], [], {}
    if len(members) != 8:
        raise ValueError('All eight original positions are required')
    for member in members:
        ident = member['member']['memberId']
        if Path(ident).name != ident:
            raise ValueError('Member path identity')
        arm, case_id = member['member']['variantId'], member['member']['caseId']
        project = case_id.rsplit('-repeat-', 1)[0]
        if project not in expected_source:
            raise ValueError('Unexpected frozen case')
        folder = evidence / 'finished' / ident
        if (folder / 'unsubmitted.json').exists():
            rows.append({'memberId': ident, 'variant': arm, 'caseId': case_id, 'submitted': False, 'nativeExecution': member.get('execution'), 'checks': [], 'generations': [], 'runs': []})
            continue
        tasks, runs = load(folder / 'tasks.json'), load(folder / 'runs.json')
        audit, cost, hypotheses = load(folder / 'audit.json'), load(folder / 'cost.json'), load(folder / 'hypotheses.json')
        run_rows = {}
        for run in runs.values():
            source = run['collectedSource']
            if source['sha256'] != expected_source[project]['source']:
                raise ValueError('Pinned source differs')
            agents = [a for s in run['attempts'] for a in s['executionConfig']['agents'].values()]
            role = 'audit_completion_worker' if run['workflow'].endswith('-check@1') else 'worker'
            for agent in agents:
                ref = agent['modelPolicy']
                if ref['policyId'] + '@' + ref['version'] != expected_refs[role] or not agent['model'].startswith(prefix):
                    raise ValueError('Main configured/effective model differs')
                if not agent.get('compactorModel', '').startswith(prefix) or agent['compactorModelPolicy']['policyId'] + '@' + agent['compactorModelPolicy']['version'] != protocol['compaction']['compactorModelPolicy']:
                    raise ValueError('Compactor model differs')
            spans = spans_for(trace_root, run)
            observed = metadata(spans, main_aliases={a['model'] for a in agents}, compactor_aliases={a['compactorModel'] for a in agents}, submission_tools={'submit_result', 'submit_results', 'submit_hypothesis_proposals'})
            if observed['unknownModelAliases']:
                raise ValueError('Unknown observed model alias')
            coverage = traces[run['runId']]['countsComplete']
            diags = [d for s in run['attempts'] for d in s.get('collectedRuntimeDiagnostics', [])]
            committed_native = sum(d.get('compaction', {}).get('generation', 0) for d in diags)
            if coverage and observed['committedCheckpoints'] > committed_native and all(d.get('complete', False) for d in diags) and bool(diags):
                raise ValueError('Successful checkpoint spans exceed complete native committed count')
            phases = {}
            for name in ('main', 'compaction', 'finalization', 'summarization'):
                phases[name] = {key: sum(d.get('modelPhases', {}).get(name, {}).get(key, 0) for d in diags) for key in ('modelCalls', 'inputTokens', 'outputTokens', 'totalTokens', 'tokenUsageUnavailable')}
            metrics = {key: sum(s.get('metrics', {}).get(key, 0) for s in run['attempts']) for key in ('modelCalls', 'inputTokens', 'outputTokens', 'totalTokens', 'toolCalls', 'toolFailures')}
            diagnostic_complete = bool(diags) and all(d.get('complete', False) for d in diags)
            if diagnostic_complete and sum(v['totalTokens'] for v in phases.values()) != metrics['totalTokens']:
                raise ValueError('Phase/aggregate usage differs')
            native_tools = [c for s in run['attempts'] for calls in s['toolCallsByAgent'].values() for c in calls['items']]
            reads = {selector(c) for c in native_tools}
            reads.discard(None)
            overview, memory_bytes, overview_payload_gaps = [], 0, 0
            for span in spans:
                if span['name'] != 'contractor.worker.tool':
                    continue
                attrs = attributes(span.get('attributes', []))
                response = attrs.get('contractor.output')
                # Content fields are not safe identifier attributes; retain only
                # read_hypothesis_results tool responses, never model content.
                for a in span.get('attributes', []):
                    if a['key'] == 'contractor.output':
                        response = a['value'].get('stringValue')
                if attrs.get('tool.name') == 'read_memory' and isinstance(response, str):
                    memory_bytes += len(response.encode())
                if attrs.get('tool.name') == 'read_hypothesis_results' and attrs.get('outcome') == 'succeeded':
                    try:
                        value = json.loads(response) if isinstance(response, str) else None
                    except (ValueError, TypeError):
                        value = None
                    if isinstance(value, dict):
                        overview.append(value)
                    else:
                        overview_payload_gaps += 1
            run_rows[run['runId']] = {
                'runId': run['runId'], 'workflow': run['workflow'], 'state': run['state'], 'deletable': run['deletable'],
                'metrics': metrics, 'phases': phases, 'diagnosticsComplete': diagnostic_complete,
                'traceComplete': coverage, 'checkpointEvidence': observed,
                'nativeCommittedCheckpoints': committed_native,
                'nativeCommitsWithoutSuccessfulOperationSpan': max(0, committed_native - observed['committedCheckpoints']),
                'compactionProgress': [d['compaction'] for d in diags if 'compaction' in d],
                'exposedBeforeSubmission': True if observed['committedBeforeSubmission'] > 0 else False if coverage and observed['acceptedSubmissionStart'] is not None and observed['committedCheckpoints'] == committed_native else None,
                'toolCounts': dict(collections.Counter(c['tool'] for c in native_tools)),
                'toolFailures': dict(collections.Counter(c['tool'] + ':' + c.get('error', {}).get('code', 'unknown') for c in native_tools if c['outcome'] != 'succeeded')),
                'exportedMemoryReadResponseBytes': memory_bytes, 'overviewResponsePayloadGaps': overview_payload_gaps,
                'termination': [dict(stageExecutionId=s['stageExecutionId'], termination=s.get('termination'), state=s['state']) for s in run['attempts'] if s['state'] != 'succeeded'],
                '_reads': reads, '_overviews': overview,
            }
        checks, generations, prior_selected, ever_selected = [], [], set(), set()
        for task in sorted(tasks, key=lambda t: t['ordinal']):
            run_id = next((a['run_id'] for a in task['collectedAttempts'] if a.get('run_id')), None)
            record = run_rows.get(run_id)
            common = {'taskId': task['document']['task_id'], 'ordinal': task['ordinal'], 'runId': run_id, 'gap': task.get('gap_code'), 'objective': task['document']['objective'], 'late': task['ordinal'] > 30, 'exposedBeforeSubmission': record['exposedBeforeSubmission'] if record else None}
            if task['document']['workflow'] == 'check':
                checks.append(common | {'hypothesis': task.get('hypothesis_snapshot'), 'items': task.get('collectedResult', {}).get('items', []), 'policySelected': bool(run_id) and runs[run_id].get('collectedDocumentDigests', {}).get('material', {}).get('sha256') == expected_source[project]['material'], 'policyRead': bool(record) and ('inputs', 'material') in record['_reads']})
                continue
            if not run_id:
                generations.append(common | {'runSubmitted': False})
                continue
            run = runs[run_id]
            context = run['collectedInputs']['analysis']
            observations = context.get('observations', [])
            selection = {o['task_id'] for o in observations}
            overviews = record['_overviews']
            seen = {o['task_id'] for view in overviews for o in view.get('observations', [])}
            if any(view.get('remaining_budget') != context['remaining_budget'] for view in overviews):
                raise ValueError('Model-visible/frozen budget differs')
            proposal = run.get('collectedProposals')
            package = None
            accepted = task.get('collectedResult', {}).get('schema') == 'contractor.audit.proposals.v1' and not task.get('gap_code') and run['state'] == 'succeeded'
            if proposal is not None:
                budget = context['remaining_budget']
                if len(proposal['work']) > budget['tasks'] or len(proposal['hypotheses']) > min(budget['hypotheses'], budget['hypothesis_revisions']):
                    raise ValueError('Saved package exceeds frozen capacity')
                package = {'hypotheses': len(proposal['hypotheses']), 'work': len(proposal['work']), 'source': run['collectedProposalSource'], 'acceptanceObserved': accepted}
            ordinals = {t['document']['task_id']: t['ordinal'] for t in tasks}
            generations.append(common | {
                'runSubmitted': True, 'remainingBudget': context['remaining_budget'], 'savedPackage': package,
                'explicitEmpty': accepted and package is not None and package['hypotheses'] == package['work'] == 0,
                'hypothesesOnly': accepted and package is not None and package['hypotheses'] > 0 and package['work'] == 0,
                'selectedObservationCount': len(selection), 'selectedObservationIds': sorted(selection),
                'observationJSONBytes': len(json.dumps(observations, ensure_ascii=False).encode()),
                'contextJSONBytes': len(json.dumps(context, ensure_ascii=False).encode()),
                'carriedFromPreviousSelection': len(selection & prior_selected), 'firstSelected': len(selection - ever_selected),
                'omittedFromPreviousSelection': len(prior_selected - selection),
                'oldestSelectedTaskOrdinal': min((ordinals[t] for t in selection), default=None),
                'overviewReadsWithPayload': len(overviews),
                'overviewResponsePayloadGaps': record['overviewResponsePayloadGaps'],
                'allSelectedOverviewDeliveryObserved': selection <= seen if overviews else None,
                'truncatedOverviewObservations': sum(bool(o.get('truncated_fields')) for view in overviews for o in view.get('observations', [])),
            })
            prior_selected = selection
            ever_selected |= selection
        assigned_hypotheses = {c['hypothesis']['id'] for c in checks if c['hypothesis']}
        member_row = {
            'memberId': ident, 'variant': arm, 'caseId': case_id, 'submitted': True, 'auditId': audit['auditId'],
            'auditState': audit['state'], 'holdState': audit['holdState'], 'stopReason': audit.get('stopReason'),
            'tokens': member['usage']['totalTokens'], 'cost': cost, 'tasks': len(tasks), 'hypotheses': len(hypotheses),
            'hypothesesWithoutAssignedChecks': sum(h['document']['id'] not in assigned_hypotheses for h in hypotheses),
            'checks': checks, 'generations': generations,
            'runs': [{k: v for k, v in r.items() if not k.startswith('_')} for r in run_rows.values()],
            'runOutcomes': dict(collections.Counter(r['state'] for r in runs.values())),
        }
        rows.append(member_row)
        review_id = hashlib.sha256(ident.encode()).hexdigest()[:12]
        if review_id in mapping:
            raise ValueError('Review ID collision')
        mapping[review_id] = ident
        packets.append({'reviewId': review_id, 'project': project, 'checks': [{k: c[k] for k in ('ordinal', 'objective', 'hypothesis', 'items')} for c in checks]})
    native = {'experimentId': protocol['experimentId'], 'expectedMembers': 8, 'members': rows, 'status': 'collected, quality requires explicit source adjudication', 'modelPoliciesVerified': True, 'nativeHumanReview': 'unscored', 'upstreamWeightsAttested': False}
    write(output / 'native-evidence.json', native)
    write(evidence / 'review-packets.json', packets)
    write(evidence / 'review-mapping.json', mapping)
    print(json.dumps({'members': len(rows), 'runs': sum(len(m['runs']) for m in rows), 'checks': sum(len(m['checks']) for m in rows), 'lateChecks': sum(c['late'] for m in rows for c in m['checks']), 'compactedCheckConclusions': sum(c['exposedBeforeSubmission'] is True for m in rows for c in m['checks'])}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('evidence', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    analyze(args.evidence, args.output)

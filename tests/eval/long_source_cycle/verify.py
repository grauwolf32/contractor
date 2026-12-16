"""Verify retained originals, source pins, exact linkage and whole-run accounting.

This verifies evidence integrity. It cannot certify the explicit source judgments
or turn an unscored native human-review result into an independent score.
"""
import argparse
import collections
import subprocess
import zipfile
from pathlib import Path

from analyze import ROOT, digest, load, write


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(evidence, output):
    protocol = load(evidence / 'protocol.json')
    need(protocol == load(output / 'protocol.json'), 'Public/private frozen protocol')
    completion = load(evidence / 'pipeline-complete.json')
    committed = subprocess.check_output(
        ['git', 'show', completion['protocolCommit'] + ':' + str((output / 'protocol.json').relative_to(ROOT))], cwd=ROOT)
    need(committed == (output / 'protocol.json').read_bytes(), 'Protocol committed before dispatch')
    native, summary, review = (load(output / name) for name in ('native-evidence.json', 'summary.json', 'agent-review.json'))
    experiment, members = (load(evidence / 'finished' / name) for name in ('experiment.json', 'members.json'))
    need(experiment['state'] == 'finished' and experiment['freshness'] == 'current', 'Settled native experiment')
    need(experiment['planSha256'] == protocol['planSha256'], 'Frozen plan identity')
    need(experiment['summary']['conclusion'] == 'inconclusive' and summary['nativeHumanReview'] == 'unscored', 'Preserve native verdict')
    need(protocol['members'] == len(members) == len(native['members']) == 8, 'All original positions')
    ids = {m['member']['memberId'] for m in members}
    need(ids == {m['memberId'] for m in native['members']}, 'No replacement/omitted member')
    need(collections.Counter((m['caseId'], m['variant']) for m in native['members']) == collections.Counter((c['id'], arm) for c in protocol['cases'] for arm in ('control', 'candidate')), 'Every frozen pair once')
    need(protocol['concurrency'] == 1 and protocol['schedulerSettings']['maxConcurrentRuns'] == 1, 'Frozen serial admission')
    need(load(evidence / 'models-after.json') == protocol['modelSettings'], 'Configured model unchanged')
    need(load(evidence / 'scheduler-after.json')['maxConcurrentRuns'] == 1, 'Final serial admission')
    observations = load(evidence / 'formal-observations.json')
    need(observations['modelsUnchanged'] and observations['scheduler']['maxConcurrentRuns'] == 1, 'Observed model/admission')
    pins = protocol['sourcePins']['sourceManifest']
    for project, manifest in pins.items():
        archive = evidence / (project + '.zip')
        need(archive.stat().st_size <= 2 << 20 and digest(archive.read_bytes()) == manifest['sha256'], 'Frozen source archive')
        with zipfile.ZipFile(archive) as source:
            need(sorted(source.namelist()) == sorted(f['path'] for f in manifest['files']), 'Exact source inventory')
            for file in manifest['files']:
                raw = source.read(file['path'])
                need(len(raw) == file['bytes'] and digest(raw) == file['sha256'], 'Exact implementation bytes')
    accepted, expected_review, runs, token_totals = 0, set(), [], collections.Counter()
    for member in native['members']:
        ident, arm = member['memberId'], member['variant']
        folder = evidence / 'finished' / ident
        if not member['submitted']:
            need((folder / 'unsubmitted.json').exists(), 'Retain unsubmitted position')
            continue
        need(member['auditState'] in ('completed', 'failed', 'cancelled') and member['holdState'] == 'released', 'Audit release')
        original_runs = load(folder / 'runs.json')
        need({r['runId'] for r in member['runs']} == set(original_runs), 'Every child Run retained')
        need(len(member['checks']) + len(member['generations']) == member['tasks'] <= 60, 'All bounded Tasks retained')
        need(member['hypotheses'] <= 40, 'Hypothesis cap')
        for run in original_runs.values():
            need(run['deletable'] and run['state'] in ('succeeded', 'failed', 'cancelled'), 'Child release')
            runs.append(run['runId'])
        tokens = sum(s.get('metrics', {}).get('totalTokens', 0) for r in original_runs.values() for s in r['attempts'])
        need(tokens == member['tokens']['value'], 'Native and every child token total')
        token_totals[arm] += tokens
        for run in member['runs']:
            if run['diagnosticsComplete']:
                need(sum(v['totalTokens'] for v in run['phases'].values()) == run['metrics']['totalTokens'], 'Phase sum')
            witness = run['checkpointEvidence']
            need(not witness['unknownModelAliases'], 'Only pinned model aliases')
            if run['exposedBeforeSubmission'] is True:
                need(witness['committedBeforeSubmission'] > 0 and witness['acceptedSubmissionStart'] is not None, 'Real checkpoint before accepted conclusion')
            need(not run['exposedBeforeSubmission'] or witness['compactorModelCalls'] > 0, 'Actual auxiliary call')
        for check in member['checks']:
            models = [i for i in check['items'] if i['author'] == 'model']
            if not models:
                continue
            need(len(models) == 1, 'One exact accepted check')
            hypothesis = check['hypothesis']
            origin = models[0]['origin']
            need(origin['task_id'] == check['taskId'] and origin['hypothesis'] == {'id': hypothesis['id'], 'revision': hypothesis['revision']}, 'Exact accepted result linkage')
            expected_review.add((ident, check['taskId'], hypothesis['id'], hypothesis['revision']))
            accepted += 1
    need(len(runs) == len(set(runs)), 'No double-counted shared child Runs')
    actual_review = {(j['memberId'], j['taskId'], j['hypothesisId'], j['hypothesisRevision']) for j in review['judgments']}
    need(len(actual_review) == len(review['judgments']) == accepted and actual_review == expected_review, 'Complete exact explicit review')
    for judgment in review['judgments']:
        need(type(judgment['correct']) is bool and type(judgment['useful']) is bool and bool(judgment['reason']), 'Explicit semantic labels and rationale')
        need(not judgment['useful'] or judgment['correct'], 'Useful requires exact correctness')
        need(bool(judgment['source']), 'Explicit source attribution')
        need(bool(judgment['groups']) and len(judgment['groups']) == len(set(judgment['groups'])), 'Explicit nonduplicated property groups')
    for arm in ('control', 'candidate'):
        need(token_totals[arm] == summary['arms'][arm]['knownTokens'], 'Whole-token denominator')
        need(summary['arms'][arm]['expectedMembers'] == 4, 'Retain original arm denominator')
        if summary['arms'][arm]['completeTokenMembers'] != 4:
            need(summary['arms'][arm]['usefulPerMillionTokens'] is None, 'Suppress partial-accounting primary yield')
    traces = load(evidence / 'trace-analysis.json')['records']
    need({r['runId'] for r in traces} == set(runs), 'Every retained Run trace inventory')
    result = {
        'status': 'passed', 'expectedOriginalMembers': 8, 'submittedMembers': sum(m['submitted'] for m in native['members']),
        'releasedChildRuns': len(runs), 'runOutcomes': dict(collections.Counter(r['state'] for m in native['members'] for r in m['runs'])),
        'acceptedExactChecks': accepted, 'agentReviewed': len(review['judgments']),
        'strictCorrect': sum(j['correct'] for j in review['judgments']), 'traceCompleteRuns': sum(r['countsComplete'] for r in traces),
        'nativeHumanReview': 'unscored', 'nativeConclusion': 'inconclusive', 'modelSelectionsVerified': native['modelPoliciesVerified'],
        'modelWeightsAttested': False, 'scope': 'Integrity/accounting verification; semantic labels remain explicit assistant source judgments.'}
    write(output / 'verification.json', result)
    print(__import__('json').dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    verify(args.evidence.resolve(), (args.output or ROOT / '.local/docs/research' / args.evidence.name).resolve())

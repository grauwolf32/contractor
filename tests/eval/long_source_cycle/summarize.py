"""Summarize explicit source judgments with all original members and phase costs."""
import argparse
import collections
from decimal import Decimal
from pathlib import Path

from analyze import load, write


def summarize(output):
    native, review = load(output / 'native-evidence.json'), load(output / 'agent-review.json')
    judged = review['judgments']
    rows = []
    for member in native['members']:
        ident = member['memberId']
        expected = set()
        for check in member['checks']:
            models = [i for i in check['items'] if i['author'] == 'model']
            if not models:
                continue
            if len(models) != 1:
                raise ValueError('One exact model judgment required per assigned Task')
            hypothesis = check['hypothesis']
            expected.add((check['taskId'], hypothesis['id'] if hypothesis else None, hypothesis['revision'] if hypothesis else None))
        supplied = [j for j in judged if j['memberId'] == ident]
        actual = {(j['taskId'], j['hypothesisId'], j['hypothesisRevision']) for j in supplied}
        if actual != expected or len(supplied) != len(expected):
            raise ValueError('Explicit review must cover every exact accepted check once')
        correct = [j for j in supplied if j['correct']]
        useful = [j for j in correct if j['useful']]
        ordinal = {c['taskId']: c['ordinal'] for c in member['checks']}
        exposure = {c['taskId']: c['exposedBeforeSubmission'] for c in member['checks']}
        late = [j for j in supplied if ordinal[j['taskId']] > 30]
        exposed = [j for j in supplied if exposure[j['taskId']] is True]
        unknown_exposure = [j for j in supplied if exposure[j['taskId']] is None]
        run_rows = member['runs']
        phase_totals = {name: sum(r['phases'][name]['totalTokens'] for r in run_rows) for name in ('main', 'compaction', 'finalization', 'summarization')}
        unavailable = sum(r['phases'][name]['tokenUsageUnavailable'] for r in run_rows for name in phase_totals)
        complete = member['submitted'] and bool(run_rows) and member['tokens']['completeness'] == 'complete' and unavailable == 0 and all(r['diagnosticsComplete'] for r in run_rows)
        if member['submitted'] and sum(r['metrics']['totalTokens'] for r in run_rows) != member['tokens']['value']:
            raise ValueError('Child/native token totals differ')
        early_groups = {group for j in useful if ordinal[j['taskId']] <= 30 for group in j['groups']}
        late_groups = {group for j in useful if ordinal[j['taskId']] > 30 for group in j['groups']}
        useful_groups = {group for j in useful for group in j['groups']}
        family_mentions = sum(len(j['groups']) for j in useful)
        row = {
            'memberId': ident, 'variant': member['variant'], 'caseId': member['caseId'], 'submitted': member['submitted'],
            'auditState': member.get('auditState'), 'holdState': member.get('holdState'), 'stopReason': member.get('stopReason'),
            'runs': len(run_rows), 'runOutcomes': member.get('runOutcomes', {}),
            'assignedChecks': len(member['checks']), 'acceptedModelChecks': len(supplied), 'strictCorrect': len(correct),
            'correctUsefulChecks': len(useful), 'usefulUniqueFamilies': len(useful_groups),
            'repeatedUsefulFamilyMentions': family_mentions - len(useful_groups),
            'lateAcceptedChecks': len(late), 'lateStrictCorrect': sum(j['correct'] for j in late),
            'lateUsefulFamilies': len(late_groups), 'lateNewUsefulFamilies': len(late_groups - early_groups),
            'checkpointExposedAcceptedChecks': len(exposed), 'checkpointExposedCorrect': sum(j['correct'] for j in exposed),
            'acceptedChecksWithUnknownExposure': len(unknown_exposure),
            'knownTokens': member.get('tokens', {}).get('value', 0), 'accountingComplete': complete,
            'phaseTokens': phase_totals, 'usageUnavailablePhases': unavailable,
            'committedCheckpoints': sum(r['checkpointEvidence']['committedCheckpoints'] for r in run_rows),
            'compactionFailures': sum(d['failures'] for r in run_rows for d in r['compactionProgress']),
            'runsWithCommittedCheckpoint': sum(r['nativeCommittedCheckpoints'] > 0 for r in run_rows),
            'failedRunsWithCommittedCheckpoint': sum(r['nativeCommittedCheckpoints'] > 0 and r['state'] != 'succeeded' for r in run_rows),
            'runsAttemptingCompaction': sum(any(d['attempts'] > 0 for d in r['compactionProgress']) for r in run_rows),
            'compactionFailureCauses': dict(collections.Counter(d['lastCause'] for r in run_rows for d in r['compactionProgress'] if d.get('lastCause'))),
            'explicitEmptyDecisions': sum(g.get('explicitEmpty', False) for g in member['generations']),
            'hypothesesOnlyDecisions': sum(g.get('hypothesesOnly', False) for g in member['generations']),
            'emptyDecisionsWithWorkSlots': sum(g.get('explicitEmpty', False) and g.get('remainingWorkRunSlots', 0) > 0 for g in member['generations']),
            'hypothesesOnlyWithWorkSlots': sum(g.get('hypothesesOnly', False) and g.get('remainingWorkRunSlots', 0) > 0 for g in member['generations']),
            'maxSelectedObservations': max((g.get('selectedObservationCount', 0) for g in member['generations']), default=0),
            'maxContextJSONBytes': max((g.get('contextJSONBytes', 0) for g in member['generations']), default=0),
            'omittedPriorSelections': sum(g.get('omittedFromPreviousSelection', 0) for g in member['generations']),
            'hypothesesWithoutAssignedChecks': member.get('hypothesesWithoutAssignedChecks', 0),
            'taskGaps': dict(collections.Counter(c['gap'] for c in member['checks'] + member['generations'] if c['gap'])),
            'policySelected': sum(c['policySelected'] for c in member['checks']), 'policyReadMatched': sum(c['policyRead'] for c in member['checks']),
            'traceComplete': bool(run_rows) and all(r['traceComplete'] for r in run_rows),
            'costEstimate': member.get('cost', {}).get('amount'), 'costCoverage': member.get('cost', {}).get('coverage', 'unavailable'),
        }
        rows.append(row)
    if len(judged) != sum(r['acceptedModelChecks'] for r in rows):
        raise ValueError('Review contains unknown extra member judgments')
    arms = {}
    sums = ('runs', 'assignedChecks', 'acceptedModelChecks', 'strictCorrect', 'correctUsefulChecks', 'usefulUniqueFamilies', 'repeatedUsefulFamilyMentions', 'lateAcceptedChecks', 'lateStrictCorrect', 'lateUsefulFamilies', 'lateNewUsefulFamilies', 'checkpointExposedAcceptedChecks', 'checkpointExposedCorrect', 'acceptedChecksWithUnknownExposure', 'knownTokens', 'committedCheckpoints', 'compactionFailures', 'explicitEmptyDecisions', 'hypothesesOnlyDecisions', 'emptyDecisionsWithWorkSlots', 'hypothesesOnlyWithWorkSlots', 'hypothesesWithoutAssignedChecks', 'omittedPriorSelections', 'runsWithCommittedCheckpoint', 'failedRunsWithCommittedCheckpoint', 'runsAttemptingCompaction')
    for arm in ('control', 'candidate'):
        members = [r for r in rows if r['variant'] == arm]
        if len(members) != 4:
            raise ValueError('Every original arm position is required')
        total = {key: sum(m[key] for m in members) for key in sums}
        total.update(expectedMembers=4, submittedMembers=sum(m['submitted'] for m in members), completeTokenMembers=sum(m['accountingComplete'] for m in members), completeTraceMembers=sum(m['traceComplete'] for m in members))
        total['phaseTokens'] = {name: sum(m['phaseTokens'][name] for m in members) for name in ('main', 'compaction', 'finalization', 'summarization')}
        total['compactionFailureCauses'] = dict(sum((collections.Counter(m['compactionFailureCauses']) for m in members), collections.Counter()))
        total['taskGaps'] = dict(sum((collections.Counter(m['taskGaps']) for m in members), collections.Counter()))
        total['knownCostEstimate'] = str(sum((Decimal(m['costEstimate']) for m in members if m['costEstimate'] is not None), Decimal(0)))
        total['costCoverage'] = 'complete' if all(m['costCoverage'] == 'complete' for m in members) else 'partial'
        total['usefulPerMillionTokens'] = total['usefulUniqueFamilies'] * 1_000_000 / total['knownTokens'] if all(m['accountingComplete'] for m in members) and total['knownTokens'] else None
        arms[arm] = total
    result = {'status': 'collected and explicitly agent-reviewed', 'experimentId': native['experimentId'], 'members': rows, 'arms': arms,
              'nativeHumanReview': 'unscored', 'scope': 'Shared controlled compaction32k, not an on/off causal experiment. Lateordinal>30; all failures/unsubmitted retained. Families include controls and conditional source properties, not vulnerabilities.',
              'lateNoveltyStatus': 'Derived descriptive split of the preregistered late window, not a separate randomized treatment.', 'noAutomaticDefaultChange': True}
    write(output / 'summary.json', result)
    print(__import__('json').dumps({'arms': arms}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    summarize(parser.parse_args().output)

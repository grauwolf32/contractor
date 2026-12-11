"""Join explicit arm-blinded source judgments to exact native identities.

No semantic matching or automatic grading: every accepted check needs a supplied
judgment keyed by the packet identity and Task ordinal, with source and reason.
"""
import argparse
import hashlib
from pathlib import Path

from analyze import load, write


def assemble(evidence, output):
    notes = load(evidence / 'manual-review-notes.json')
    native = load(output / 'native-evidence.json')
    if len(notes['notes']) > 480:
        raise ValueError('Review bound')
    supplied = {(j['reviewId'], j['ordinal']): j for j in notes['notes']}
    if len(supplied) != len(notes['notes']):
        raise ValueError('Duplicate supplied judgment')
    judgments, expected = [], set()
    for member in native['members']:
        review_id = hashlib.sha256(member['memberId'].encode()).hexdigest()[:12]
        for check in member['checks']:
            items = [i for i in check['items'] if i['author'] == 'model']
            if not items:
                continue
            if len(items) != 1:
                raise ValueError('Expected one exact accepted check')
            key = review_id, check['ordinal']
            expected.add(key)
            if key not in supplied:
                raise ValueError('Missing explicit judgment: ' + str(key))
            judgment = supplied[key]
            if type(judgment['correct']) is not bool or type(judgment['useful']) is not bool:
                raise ValueError('Explicit boolean judgments required')
            if judgment['useful'] and not judgment['correct']:
                raise ValueError('Exact correctness required for useful credit')
            hypothesis = check['hypothesis']
            judgments.append({
                'memberId': member['memberId'], 'taskId': check['taskId'],
                'hypothesisId': hypothesis['id'], 'hypothesisRevision': hypothesis['revision'],
                'ordinal': check['ordinal'], 'statementSHA256': hypothesis['statementSHA256'], 'scopeSHA256': hypothesis['scopeSHA256'],
                'modelVerdict': items[0]['verdict'],
                **{k: judgment[k] for k in ('correct', 'useful', 'groups', 'source', 'reason')},
            })
    if set(supplied) != expected:
        raise ValueError('Unknown or unaccepted check in supplied review')
    write(output / 'agent-review.json', {
        'reviewer': notes['reviewer'], 'strictRule': notes['strictRule'],
        'nativeHumanReview': 'unscored', 'grouping': 'Explicit post-hoc source property families, once per Audit; bundled checks may span several families.',
        'blindnessLimit': 'Packets omit arm labels, but one assistant conducted the study and source review; not independent or double-blind.',
        'judgments': judgments,
    })
    print(__import__('json').dumps({'explicitJudgments': len(judgments)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('evidence', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assemble(args.evidence, args.output)

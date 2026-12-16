"""Summarize every original member and explicit source-review judgments."""
import collections,decimal,json
from pathlib import Path
R=Path(__file__).resolve().parents[3];D=R/'.local/docs/research/narrow-audit-cycle-20261211'
x=json.loads((D/'native-evidence.json').read_text());j=json.loads((D/'agent-review.json').read_text());rows=[];terms=collections.Counter();runtime_codes=collections.Counter()
for m in x['members']:
 js=[v for v in j['judgments']if v['memberId']==m['memberId']];accepted=[c for c in m['checks']if c['items']]
 for c in accepted:
  origin=c['items'][0]['origin'];h=c['hypothesis']
  if origin['audit_id']!=m['auditId']or origin['task_id']!=c['taskId']or origin['hypothesis']!={'id':h['id'],'revision':h['revision']}or origin['run_id']!=c['runId']:raise RuntimeError('Exact result/hypothesis linkage differs')
 bykey={(v['taskId'],v['hypothesisId'],v['hypothesisRevision'])for v in js}
 if bykey!={(c['taskId'],c['hypothesis']['id'],c['hypothesis']['revision'])for c in accepted}:raise RuntimeError('Agent review linkage differs')
 for t in m['terminations']:
  terms[t['termination']['code']]+=1
  for d in (t.get('diagnostics')or{}).get('items',[]):runtime_codes[d['code']]+=1
 good={v['group']for v in js if v['correct']and v['useful']};target={'attachment-read','participant-delegation'}if m['caseId'].startswith('case-vault')else{'initial-state','self-approval'}
 genuine_empty=sum(g['runState']=='succeeded'and isinstance(g['proposal'],dict)and not g['proposal'].get('work')and not g['proposal'].get('hypotheses')for g in m['generations'])
 continuations=[g for g in m['generations']if g['sourceKind']=='continuation'];usable=[g for g in continuations if g['runState']=='succeeded']
 row=dict(memberId=m['memberId'],variant=m['variant'],caseId=m['caseId'],auditState=m['auditState'],holdState=m['holdState'],runs=m['runs'],runOutcomes=m['runOutcomes'],assignedChecks=len(m['checks']),acceptedChecks=len(accepted),strictCorrect=sum(v['correct']for v in js),usefulUniqueFamilies=len(good),knownTargetCovered=len(target&good),knownTargetDenominator=2,knownTokens=m['tokens']['value'],tokenCompleteness=m['tokens']['completeness'],tokenUsageUnavailable=m['usageUnavailablePhases'],diagnosticGaps=m['diagnosticGaps'],costEstimate=m['cost']['amount'],costCoverage=m['cost']['coverage'],traceComplete=m['traceComplete'],canonicalFindingRecords=len(m['findings']),policySelected=sum(c['policySelected']for c in m['checks']),policyRead=sum(c['policyRead']for c in m['checks']),validEmptyDecisions=genuine_empty,continuations=len(continuations),successfulContinuations=len(usable),allSuccessfulContinuationsReadOverview=all(g['overviewReads']and g['allSelectedObserved']for g in usable),technicalClean=m['runOutcomes'].get('failed',0)==0 and m['diagnosticGaps']==0)
 rows.append(row)
arms={}
for arm in ['control','candidate']:
 a=[r for r in rows if r['variant']==arm];keys=['runs','assignedChecks','acceptedChecks','strictCorrect','usefulUniqueFamilies','knownTargetCovered','knownTargetDenominator','knownTokens','tokenUsageUnavailable','diagnosticGaps','canonicalFindingRecords','policySelected','policyRead','validEmptyDecisions','continuations','successfulContinuations']
 arms[arm]={k:sum(r[k]for r in a)for k in keys};arms[arm].update(members=4,technicalClean=sum(r['technicalClean']for r in a),completeTokenMembers=sum(r['tokenCompleteness']=='complete'for r in a),completeTraceMembers=sum(r['traceComplete']for r in a),costEstimate=str(sum(decimal.Decimal(r['costEstimate'])for r in a)),costCoverage='complete'if all(r['costCoverage']=='complete'for r in a)else'partial',usefulPerMillionTokens=None,tokenYieldReason='Aggregate efficiency not estimated: one or more original members have incomplete token usage and infrastructure interruption.')
clean_pairs=[]
for case in sorted({r['caseId']for r in rows}):
 pair={r['variant']:r for r in rows if r['caseId']==case}
 if all(r['technicalClean']and r['tokenCompleteness']=='complete'for r in pair.values()):clean_pairs.append(dict(caseId=case,control=pair['control'],candidate=pair['candidate']))
# Post-hoc diagnostic on four matched *successful* Case Vault checker pairs,
# not the primary whole-Audit contrast and not an independent experiment.
checker=[]
for case in ['case-vault-repeat-1','case-vault-repeat-2']:
 for group in ['attachment-read','participant-delegation']:
  p={}
  for arm in ['control','candidate']:
   m=next(m for m in x['members']if m['caseId']==case and m['variant']==arm);v=next(v for v in j['judgments']if v['memberId']==m['memberId']and v['group']==group);c=next(c for c in m['checks']if c['taskId']==v['taskId'])
   if c['runState']!='succeeded'or not c['runReportsComplete']:raise RuntimeError('Diagnostic pair incomplete')
   p[arm]=dict(runId=c['runId'],**c['runMetrics'])
  checker.append(dict(caseId=case,group=group,**p))
ct={a:sum(p[a]['totalTokens']for p in checker)for a in ['control','candidate']}
result=dict(status='complete with infrastructure limitations',members=rows,arms=arms,primaryInference='inconclusive',nativeHumanReview='unscored',terminationCounts=dict(terms),runtimeDiagnosticCounts=dict(runtime_codes),cleanPairs=clean_pairs,posthocChecker=dict(label='Descriptive, selected after observing infrastructure interruptions; only four successful matched Case Vault checks per arm, not a whole-Audit benefit.',pairs=checker,totalTokens=ct,relativeTokenChange=ct['candidate']/ct['control']-1))
(D/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'arms':arms,'terminationCounts':dict(terms),'cleanPairs':[p['caseId']for p in clean_pairs],'posthocCheckerTokens':ct,'posthocDelta':ct['candidate']/ct['control']-1},ensure_ascii=False,indent=2))

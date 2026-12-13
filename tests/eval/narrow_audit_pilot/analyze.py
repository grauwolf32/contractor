"""Compact native evidence for agent review; never infer semantic quality from text matching."""
import argparse,base64,collections,hashlib,json
from pathlib import Path

def load(p):return json.loads(p.read_text())
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def selector(c):
 if c['tool']!='read_artifact'or c['outcome']!='succeeded'or c.get('argumentsTruncated'):return None
 try:
  a=json.loads(c.get('argumentsJson','{}'));cur=a.get('cursor');d=json.loads(base64.urlsafe_b64decode(cur.split('.')[0]+'='*(-len(cur.split('.')[0])%4)))if cur else{}
  return a.get('namespace')or d.get('namespace'),a.get('name')or d.get('name')
 except (ValueError,TypeError,KeyError):return None

def analyze(root,output):
 freeze=load(root/'freeze.json');members=load(root/'finished/members.json');rows=[];packets=[];traces={r['runId']:r for r in load(root/'trace-analysis.json')['records']};mapping={}
 if len(members)!=8:raise RuntimeError('Expected every original member')
 selected=next(m for m in freeze['modelSettings']['models']if m['id']==freeze['modelSettings']['selection']['defaultModel'])
 model_prefix=selected['upstreamModel']+'@'+selected['digest'].split(':')[1][:16]
 expected_models={'worker':model_prefix+'/worker-model','audit_completion_worker':model_prefix+'/audit-completion-model'}
 for member in members:
  m=member['member'];folder=root/'finished'/m['memberId'];tasks=load(folder/'tasks.json');hyps=load(folder/'hypotheses.json');runs=load(folder/'runs.json');audit=load(folder/'audit.json');cost=load(folder/'cost.json')
  case='case_vault'if m['caseId'].startswith('case-vault')else'expense_desk';source=freeze['inputs'][case]['source'];policy=freeze['inputs'][case]['material'];policies=[];tools=collections.Counter();errors=collections.Counter();records=[];generate=[]
  for r in runs.values():
   if r['collectedSource']['sha256']!=source:raise RuntimeError('Exact source mismatch')
   for st in r['attempts']:
    for agent in st['executionConfig']['agents'].values():
     p=agent['modelPolicy'];ref=p['policyId']+'@'+p['version'];role='audit_completion_worker'if r['workflow'].startswith('audit-source-check@')else'worker'
     if agent['model']!=expected_models[role] or ref!=selected['policies'][role]:raise RuntimeError('Configured model/policy mismatch')
     policies.append(dict(model=agent['model'],policy=ref,digest=p['digest']))
    for calls in st['toolCallsByAgent'].values():
     for c in calls['items']:
      tools[c['tool']]+=1
      if c['outcome']!='succeeded':errors[c['tool']+':'+c.get('error',{}).get('code','unknown')]+=1
  for t in tasks:
   rid=next((x.get('run_id')for x in t['collectedAttempts']if x.get('run_id')),None);r=runs.get(rid);calls=[c for st in r['attempts']for calls in st['toolCallsByAgent'].values()for c in calls['items']]if r else[]
   trace=traces.get(rid,{});common=dict(taskId=t['document']['task_id'],ordinal=t['ordinal'],runId=rid,runState=r['state']if r else'unsubmitted',gap=t.get('gap_code'),traceComplete=trace.get('countsComplete',False),objective=t['document']['objective'],runMetrics={k:sum(st.get('metrics',{}).get(k,0)for st in r['attempts'])for k in ['modelCalls','inputTokens','outputTokens','totalTokens','toolCalls','toolFailures']}if r else None,runReportsComplete=bool(r)and all(st.get('metrics',{}).get('reportsComplete',False)for st in r['attempts']))
   if t['document']['workflow']=='check':
    items=t.get('collectedResult',{}).get('items',[]);actual=r.get('collectedDocumentDigests',{}).get('material',{}).get('sha256')if r else None;reads={selector(c)for c in calls};reads.discard(None)
    assigned=t['document']['inputs'].get('material',{}).get('digest')
    if r and actual!=assigned:raise RuntimeError('Task/Run selected material mismatch')
    records.append(dict(**common,hypothesis=t.get('hypothesis_snapshot'),items=items,policySelected=actual==policy,policyRead=actual==policy and ('inputs','material')in reads,assignedMaterialDigest=actual))
   else:
    ctx=r.get('collectedInputs',{}).get('analysis',{})if r else{};seen={}
    for o in trace.get('hypothesisResultToolOutputs',[]):
     if isinstance(o,dict):seen.update({v['task_id']:v for v in o.get('observations',[])})
    expected={o['task_id']for o in ctx.get('observations',[])};generate.append(dict(**common,sourceKind=t['source']['kind'],selectedObservations=len(expected),overviewReads=sum(c['tool']=='read_hypothesis_results'and c['outcome']=='succeeded'for c in calls),allSelectedObserved=expected<=set(seen),proposal=t.get('collectedResult')))
  token=member['usage']['totalTokens'];unavailable=sum(phase.get('tokenUsageUnavailable',0)for r in runs.values()for st in r['attempts']for diag in st.get('collectedRuntimeDiagnostics',[])for phase in diag.get('modelPhases',{}).values())
  diagnostic_gaps=sum(not st.get('collectedRuntimeDiagnostics') or not all(v.get('complete',False)for v in st['collectedRuntimeDiagnostics'])for r in runs.values()for st in r['attempts'])
  terminations=[dict(runId=r['runId'],stageState=st['state'],termination=st.get('termination'),diagnostics=st.get('diagnostics'),runtimeDiagnostics=st.get('collectedRuntimeDiagnostics'))for r in runs.values()for st in r['attempts']if st['state']!='succeeded']
  findings=load(folder/'findings.json')
  row=dict(usageUnavailablePhases=unavailable,diagnosticGaps=diagnostic_gaps,terminations=terminations,findings=[dict(findingId=v['findingId'],title=v['title'],claim=v['claim'],firstReceiptId=v['firstReceiptId'],firstProposal=v['firstProposal'],sourceReceipts=[z['receiptId']for z in v['collectedSources']])for v in findings],memberId=m['memberId'],variant=m['variantId'],caseId=m['caseId'],auditId=audit['auditId'],auditState=audit['state'],holdState=audit['holdState'],stopReason=audit.get('stopReason'),tokens=token,cost=cost,tasks=len(tasks),hypotheses=len(hyps),runs=len(runs),runOutcomes=dict(collections.Counter(r['state']for r in runs.values())),checks=records,generations=generate,toolCalls=dict(tools),toolFailures=dict(errors),effectivePolicies=[dict(t)for t in sorted({tuple(sorted(v.items()))for v in policies})],traceComplete=all(traces[r['runId']]['countsComplete']for r in runs.values()))
  rows.append(row);review_id=hashlib.sha256(m['memberId'].encode()).hexdigest()[:10];mapping[review_id]=m['memberId']
  packets.append(dict(reviewId=review_id,case=case,hypotheses=hyps,checks=[{k:v for k,v in c.items()if k not in ['runId','taskId','traceComplete']}for c in records]))
 result=dict(status='collected',experimentId=freeze['experimentId'],members=rows,expectedMembers=8,modelPoliciesVerified=True,upstreamWeightsAttested=False,traceComplete=all(r['traceComplete']for r in rows),review='Agent adjudication separate; no automatic semantic scoring')
 write(output/'native-evidence.json',result);write(root/'review-packets.json',packets);write(root/'review-mapping.json',mapping)
 print(json.dumps({'members':len(rows),'runs':sum(r['runs']for r in rows),'checks':sum(len(r['checks'])for r in rows),'traceComplete':result['traceComplete'],'modelsVerified':True}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('evidence_root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();analyze(a.evidence_root,a.output)

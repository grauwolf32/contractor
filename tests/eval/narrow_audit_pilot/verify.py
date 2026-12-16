"""Verify native denominators, complete membership, exact results and accounting."""
import argparse,collections,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[3];D=R/'.local/docs/research/narrow-audit-cycle-20261211'
def need(c,m):
 if not c:raise RuntimeError(m)
def read(p):return json.loads(p.read_text())
def main(root):
 n=read(D/'native-evidence.json');s=read(D/'summary.json');j=read(D/'agent-review.json');p=read(D/'protocol.json');raw=read(root/'finished/members.json')
 need(len(n['members'])==len(raw)==8,'Original eight members')
 need({m['memberId']for m in n['members']}=={m['member']['memberId']for m in raw},'Complete membership')
 need(collections.Counter(m['variant']for m in n['members'])=={'control':4,'candidate':4},'Arms')
 need(len({m['caseId']for m in n['members']})==4,'Four pairs')
 runs=0;tokens=collections.Counter();accepted=0
 for m in n['members']:
  need(m['auditState']in ['completed','failed','cancelled']and m['holdState']=='released','Audit release')
  native_runs=read(root/'finished'/m['memberId']/'runs.json');need(all(r['deletable']for r in native_runs.values()),'Child Run release');runs+=len(native_runs)
  child=sum(st.get('metrics',{}).get('totalTokens',0)for r in native_runs.values()for st in r['attempts']);need(child==m['tokens']['value'],'Child/native token total');tokens[m['variant']]+=child
  for c in m['checks']:
   if c['items']:
    accepted+=1;origin=c['items'][0]['origin'];h=c['hypothesis'];need(origin['task_id']==c['taskId']and origin['hypothesis']=={'id':h['id'],'revision':h['revision']},'Exact result linkage')
 for arm in ['control','candidate']:need(tokens[arm]==s['arms'][arm]['knownTokens'],'No double-counted parent tokens')
 need(runs==58 and accepted==32 and sum(len(m['checks'])for m in n['members'])==33,'Execution/check denominators')
 need(len(j['judgments'])==32 and sum(v['correct']for v in j['judgments'])==31,'Review coverage')
 need(p['members']==8 and p['concurrency']==4 and p['planSha256']==read(root/'finished/experiment.json')['planSha256'],'Frozen plan')
 need(read(root/'finished/experiment.json')['summary']['conclusion']=='inconclusive','Native verdict preserved')
 need(s['terminationCounts']=={'worker_unavailable':3,'allocation_preparation_failed':2},'All interrupted Runs')
 for arm in ['control','candidate']:need(s['arms'][arm]['usefulPerMillionTokens']is None,'No efficiency estimate with partial accounting')
 traces=read(root/'trace-analysis.json')['records'];bad=[t['runId']for t in traces if not t['countsComplete']]
 out=dict(status='passed',nativeMembers=8,releasedAudits=8,releasedChildRuns=runs,assignedChecks=33,acceptedLinkedChecks=accepted,agentReviewed=32,strictCorrect=31,traceCompleteRuns=len(traces)-len(bad),traceIncompleteRunIds=bad,modelSelectionsVerified=n['modelPoliciesVerified'],modelRevisionAttested=False,primaryConclusion='inconclusive',completeTokenMembers={a:s['arms'][a]['completeTokenMembers']for a in s['arms']},scope='Integrity and accounting checks; semantic labels are explicit agent review, not human scores.')
 (D/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('evidence_root',type=Path);main(a.parse_args().evidence_root)

"""Bounded observation inventory;never grants capture completeness across collector-gap."""
import json
from pathlib import Path
import sys
WORK=Path('/Users/ruslan/src/contractor/.local/worktrees/eval-i1-m1-20261129')
sys.path.insert(0,str(WORK/'tests/eval/graph_annotation_consumption'))
import study_live as l
ROOT=Path(__file__).resolve().parent

def observed_spans(run):
 folder=ROOT/'evidence/traces'/run['runId'];paths=sorted(folder.glob('*.json'))
 if not 0<len(paths)<=l.owner.traces.MAX_SPANS:raise ValueError('observation packet bound')
 stages={x['stageExecutionId'] for x in run['attempts']};spans={};size=0
 for p in paths:
  size+=p.stat().st_size
  if size>l.owner.traces.MAX_TRACE_BYTES:raise ValueError('observation byte bound')
  for resource in json.loads(p.read_text()).get('resourceSpans',[]):
   attrs=l.owner.traces.attributes(resource['resource']['attributes'])
   if attrs.get('contractor.run.id')!=run['runId'] or attrs.get('contractor.stage_execution.id') not in stages:raise ValueError('foreign observed trace attribution')
   for scope in resource.get('scopeSpans',[]):
    for span in scope.get('spans',[]):
     key=span['traceId'],span['spanId']
     if key in spans and spans[key]!=span:raise ValueError('conflicting observed identity')
     spans[key]=span
     if len(spans)>l.owner.traces.MAX_SPANS:raise ValueError('observation span bound')
 return list(spans.values())

if __name__=='__main__':
 gap=ROOT/'evidence/collector-gap';values={'captureCompleteness':'unavailable' if gap.exists() else 'not established','gap':gap.read_text() if gap.exists() else None,'doesNotOverrideStrictCaptureGate':True,'runs':{},'grep':[]}
 for study in ['i1','m1']:
  for p in sorted((ROOT/study/'members').glob('*.json')):
   record=json.loads(p.read_text());run=record['run'];spans=observed_spans(run);values['runs'][run['runId']]={'study':study,'uniqueObservedSpans':len(spans),'captureCompleteness':'unavailable' if gap.exists() else 'not established','strictAtCollection':record['debug']}
   for span in spans:
    if span['name']!='contractor.worker.tool':continue
    attrs=l.owner.traces.attributes(span.get('attributes',[]))
    if attrs.get('tool.name')!='grep':continue
    inp=json.loads(attrs['contractor.input']);out=json.loads(attrs['contractor.output']);values['grep'].append({'study':study,'case':record['member']['caseId'],'parameters':inp,'scannedPaths':out.get('scannedPaths'),'scannedBytes':out.get('scannedBytes'),'matches':len(out.get('matches',[])),'incomplete':out.get('incomplete'),'error':out.get('error')})
 l.save(ROOT/'observed-inventory.json',values)
 print('Partial observed Run-scoped traces',len(values['runs']),'gap',values['gap'],'strict global gate remains unavailable')
 from collections import Counter
 print('grep observations',len(values['grep']),'zero-scanned',sum(x['scannedPaths']==0 for x in values['grep']))
 for row in [x for x in values['grep'] if x['scannedPaths']==0][:6]:print(json.dumps(row))

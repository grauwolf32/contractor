"""Read selected immutable evidence after review freeze;count root usage once."""
from ops import *
from decimal import Decimal
import collections,math
sys.path.insert(0,str(WORK/'tests/eval/graph_annotation_consumption'))
import study_live as l
from observed_inventory import observed_spans

def metrics(rows,expected=12):
 d={'expected':expected,'observed':len(rows),'publication':sum(x['publication'] for x in rows),'format':sum(x['format'] for x in rows),'citations':sum(x['citations'] for x in rows),'content':sum(x['content'] for x in rows),'endToEnd':sum(x['quality']=='pass' for x in rows),'items':sum(x['items'] for x in rows),'accepted':sum(x['accepted'] for x in rows),'criticalUnsupported':sum(x['criticalUnsupported'] for x in rows),'wholeCritical':sum(x['wholeCritical'] for x in rows),'knownUSD':str(sum((Decimal(x['cost']['amount'] or '0') for x in rows),Decimal(0))),'costCompleteness':dict(collections.Counter(x['cost']['coverage'] for x in rows)),'debugObserved':sum(x['debug']['status'] in {'observed','partial_observed'} for x in rows),'graphActivated':sum(x['graphCalls']>0 for x in rows),'notesRead':sum(x['notesRead'] for x in rows),'workerToolTraceRuns':sum(bool(x['observedTools']) for x in rows),'toolSpans':sum(sum(x['observedTools'].values()) for x in rows),'graphCalls':sum(x['graphCalls'] for x in rows),'toolOutcomes':dict(sum((collections.Counter(x['toolOutcomes']) for x in rows),collections.Counter()))}
 for measure in ['inputTokens','outputTokens','totalTokens','modelCalls','toolCalls','toolFailures','cachedInputTokens']:
  values=[x['usage'].get(measure) for x in rows];values=[x for x in values if x is not None]
  d[measure]={'known':sum(x['value'] or 0 for x in values),'completeness':dict(collections.Counter(x['completeness'] for x in values))}
 if rows and rows[0]['study']=='i1':d.update(positiveMatched=sum(x['matchedExpected'] for x in rows if x['sourceCase']!='t02-java'),recognizedPrimary=sum(x['recognizedPrimaryPredicate'] for x in rows),positiveOpportunities=(9 if expected==12 else (0 if rows[0]['sourceCase']=='t02-java' else 3)),negativeCorrect=sum(x['negativeCorrect'] for x in rows if x['sourceCase']=='t02-java'))
 else:d.update(correctClaims=sum(x.get('correctClaims',0) for x in rows),correctVerdicts=sum(x['correctVerdicts'] for x in rows),expectedClaims=expected*2)
 return d

summary={'date':'2026-11-29','task':'V510-001','sameDemo':True,'model':'openrouter/z-ai/glm-5.3-flash','configuredModelUnchanged':True,'concurrency':8,'studies':{},'review':'Same Codex curator/source reviewer;partial arm/outcome/cost masking;not independent human or exploit verification','priceBasis':'reported;cache/provider effects not isolated;root Run total once,including ordinary finalization;review/curation unmetered'}
public=OWN/'public';public.mkdir(exist_ok=True)
for study in ['i1','m1']:
 folder=OWN/study;m=json.loads((folder/'manifest.json').read_text());frozen=json.loads((folder/'reviews-frozen.json').read_text());rows=[]
 c=client();exp=m['experiment']['id'];base='/v1/eval-experiments/'+exp
 for mid in m['memberOrder']:
  value=json.loads((folder/'members'/(mid+'.json')).read_text());review_path=folder/'reviews'/(mid+'.json');review=json.loads(review_path.read_text())
  if l.r.digest(review_path.read_bytes())!=frozen['reviews'][mid]:raise RuntimeError('review freeze drift')
  member=value['member'];quality=l.scoring.summarize(value,review,json.loads((folder/'private-truth.json').read_text())[member['caseId']],study)
  run=value['run'];tools=collections.Counter();outcomes=collections.Counter();notes=False;tool_errors=[];empty=collections.Counter();coverage=[];verdicts=0
  if study=='m1' and value['parsed']:
   truth={x['id']:('supported' if x['supported'] else 'refuted') for x in json.loads((folder/'private-truth.json').read_text())[member['caseId']]['claims']}
   verdicts=sum(x['verdict']==truth[x['id']] for x in value['parsed']['items'])
  try:
   spans=observed_spans(run)  # Diagnostic inventory only;does not grant strict capture coverage.
   for span in spans:
    if span['name']!='contractor.worker.tool':continue
    attrs=l.owner.traces.attributes(span.get('attributes',[]));name=attrs.get('tool.name');tools[name]+=1;outcomes[attrs.get('outcome','unavailable')]+=1
    inp=json.loads(attrs.get('contractor.input','{}'));output=json.loads(attrs.get('contractor.output','{}'))
    if name=='read_file' and inp.get('path')=='research-support/trace.diff':notes=True
    if name in l.r.GRAPH and isinstance(output,dict):
     if output.get('items')==[]:empty[name]+=1
     if name=='graph_summary':coverage.append({k:output[k] for k in ['entrypointCount','nodeCount','edgeCount','coverage'] if k in output})
    if isinstance(output,dict) and output.get('error'):tool_errors.append({'tool':name,'code':output['error'].get('code') if isinstance(output['error'],dict) else type(output['error']).__name__})
  except (ValueError,KeyError):spans=[]
  report_rel='reports/'+study+'-'+mid[:12]+'.md';dest=public/report_rel;dest.parent.mkdir(exist_ok=True)
  source=folder/'artifacts'/mid/'report.md'
  if source.exists():dest.write_bytes(source.read_bytes())
  rows.append({'study':study,'memberId':mid,'caseId':member['caseId'],'sourceCase':m['cases'][member['caseId']]['sourceCase'],'arm':member['variantId'],'sample':member['sample'],'runId':run['runId'],'state':run['state'],'released':run['deletable'],'publication':quality['publication'],'format':quality['format'],'formatError':value['formatError'],'citations':quality['citations'],'content':quality['content'],'quality':quality['status'],'items':quality['items'],'accepted':quality['accepted'],'criticalUnsupported':quality['criticalUnsupported'],'wholeCritical':quality['wholeReportCriticalUnsupported'],'matchedExpected':quality.get('matchedExpected'),'negativeCorrect':quality.get('negativeControlCorrect'),'correctClaims':quality.get('correctClaims'),'usage':value['nativeRow']['usage'],'cost':value['cost'],'debug':{'status':'partial_observed' if spans else 'unavailable','uniqueSpans':len(spans),'completeSDKCapture':False,'captureCompleteness':'unavailable','strictAtCollection':value['debug']},'observedTools':dict(tools),'toolOutcomes':dict(outcomes),'toolErrors':tool_errors,'emptyGraphResults':dict(empty),'graphCoverage':coverage,'correctVerdicts':verdicts,'recognizedPrimaryPredicate':any(x.get('matchedExpected') for x in review['labels']),'graphCalls':sum(tools[name] for name in l.r.GRAPH),'notesRead':notes,'reviewReason':review['reason'],'reviewLabels':review['labels'],'report':report_rel,'reportSHA256':l.r.digest(source.read_bytes()) if source.exists() else None,'resultSHA256':value['resultReceipt']['recordSha256']})
 final=json.loads((folder/'dispatch-final.json').read_text());current=c.request('GET',base);pairs=c.request('GET',base+'/pairs?limit=100');l.save(folder/'native-current.json',current);l.save(folder/'native-pairs.json',pairs)
 arms={arm:metrics([x for x in rows if x['arm']==arm]) for arm in ['control','candidate']}
 paired={}
 for x in rows:paired.setdefault((x['caseId'],x['sample']),{})[x['arm']]=x['quality']=='pass'
 a=sum(x['candidate'] and not x['control'] for x in paired.values());b=sum(x['control'] and not x['candidate'] for x in paired.values());n=a+b
 p=min(1,2*sum(math.comb(n,k) for k in range(min(a,b)+1))/2**n) if n else 1
 summary['studies'][study]={'experiment':exp,'projectId':m['projectId'],'planSHA256':m['experiment']['planSHA256'],'expected':24,'terminal':len(rows),'released':sum(x['released'] for x in rows),'peakActive':final['peakActive'],'stopReason':final['stopReason'],'unsubmitted':final['unsubmitted'],'arms':arms,'pairedDiscordance':{'candidateOnlyPass':a,'controlOnlyPass':b,'exactTwoSidedSignP':p,'unitWarning':'12matched replicates/blocks;four source projects;not independent population evidence'},'cases':{case:{arm:metrics([x for x in rows if x['sourceCase']==case and x['arm']==arm],expected=3) for arm in ['control','candidate']} for case in ['t01-python','t02-java','t03-go','t04-typescript']},'native':{'state':current['state'],'freshness':pairs['freshness'],'summary':pairs['experimentSummary']},'rows':rows}
 if study=='m1':
  producers=json.loads((folder/'producer-library.json').read_text());summary['producerLibrary']={'blocks':12,'priorStructuralPass':sum(x['priorStructuralPass'] for x in producers),'historicalKnownUSD':str(sum((Decimal(x['cost']['amount'] or '0') for x in producers),Decimal(0))),'historicalTotalTokens':sum(x['usage']['totalTokens']['value'] for x in producers),'records':producers,'interpretation':'fixed R10candidate library;new native usage excludes producer;combined/amortized scenarios descriptive across releases/time'}
summary['telemetry']={'campaignGap':json.loads((OWN/'collector-rotation.json').read_text())['campaignGap'],'originalCollectorRestored':True,'strictCoverage':'unavailable','packetInventory':'observed packets only,never absence proof or complete SDK capture'}
summary['development']=json.loads((OWN/'development-summary.json').read_text())
l.save(public/'summary.json',summary)
print('Built root-only accounted summary after frozen reviews')

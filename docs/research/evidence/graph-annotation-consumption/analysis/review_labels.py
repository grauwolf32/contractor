"""Serialize attributed human-readable source judgments against exact item hashes."""
from pathlib import Path
import json,sys,datetime
ROOT=Path(__file__).resolve().parent
WORK=Path('/Users/ruslan/src/contractor/.local/worktrees/eval-i1-m1-20261129')
sys.path.insert(0,str(WORK/'tests/eval/graph_annotation_consumption'))
import study_live as l
study=sys.argv[1];folder=ROOT/study;judgments=json.loads((folder/'manual-judgments.json').read_text());index=json.loads((folder/'review-packet-index.json').read_text())
if set(index)!=set(judgments):raise ValueError('full fixed review denominator required')
reviews={}
for alias,mid in index.items():
 packet=json.loads((folder/'review-packets'/(alias+'.json')).read_text());parsed=packet['parsed'] or {'items':[]};value=judgments[alias];labels=[]
 if len(value['items'])!=len(parsed['items']):raise ValueError('item review denominator '+alias)
 for item,decision in zip(parsed['items'],value['items'],strict=True):
  # Every accepted dimension is an explicit source judgment;no keyword or arm defaults.
  keys=['grounded','onPath','causalSupported','impactBounded','criticalUnsupported', 'matchedExpected' if study=='i1' else 'reasoningCorrect']
  if len(decision['dimensions'])!=len(keys) or any(type(x)is not bool for x in decision['dimensions']):raise ValueError('explicit boolean dimension review')
  labels.append({'itemSHA256':item['sha256'],**dict(zip(keys,decision['dimensions'],strict=True)),'reason':decision['reason']})
 review={'labels':labels,'wholeReportCriticalUnsupported':value['wholeCritical'],'reason':value['reason']}
 if study=='i1':review['negativeControlCorrect']=value['negativeCorrect']
 l.save(folder/'reviews'/(mid+'.json'),review);reviews[mid]=l.r.digest((folder/'reviews'/(mid+'.json')).read_bytes())
if (folder/'reviews-frozen.json').exists():raise ValueError('already frozen;do not rewrite review identities')
l.save(folder/'reviews-frozen.json',{'reviewer':'Codex same curator;source adjudication;not independent human','masking':'partial;arm/outcome/cost omitted from packet;source/style may reveal treatment','frozenAt':datetime.datetime.now(datetime.UTC).isoformat(),'reviews':reviews})
print('Frozen attributed reviews',len(reviews),'before cost unmask/native assessment')

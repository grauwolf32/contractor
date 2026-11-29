"""Content-addressed packets omit arm,outcome,Run IDs and usage/cost."""
from pathlib import Path
import json,hashlib,sys
ROOT=Path(__file__).resolve().parent
WORK=Path('/Users/ruslan/src/contractor/.local/worktrees/eval-i1-m1-20261129')
sys.path.insert(0,str(WORK/'tests/eval/graph_annotation_consumption'))
import study_live as l
study=sys.argv[1];folder=ROOT/study;manifest=json.loads((folder/'manifest.json').read_text());index={}
for p in sorted((folder/'members').glob('*.json')):
 value=json.loads(p.read_text());mid=value['member']['memberId'];parsed=value['parsed'];path=folder/'artifacts'/mid/'report.md'
 raw=path.read_bytes() if path.exists() else b'';alias=hashlib.sha256((mid+'v510mask').encode()).hexdigest()[:12]
 packet={'alias':alias,'study':study,'sourceCase':manifest['cases'][value['member']['caseId']]['sourceCase'],'reportSHA256':l.r.digest(raw),'parsed':parsed,'formatError':value['formatError'],'report':raw.decode()}
 l.save(folder/'review-packets'/(alias+'.json'),packet);index[alias]=mid
l.save(folder/'review-packet-index.json',index)
print('Packets',len(index),'arm/outcome/cost omitted;source/style may reveal arm')

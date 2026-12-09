"""Thin native Eval setup/observation over the existing public SDK.

Server owns dispatch, receipts, budgets, cancellation, results and accounting.
No external member dispatcher or automated semantic scorer is introduced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def encoded(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def digest(raw):
    return 'sha256:' + hashlib.sha256(raw).hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def get(client, path):
    response = client._request('GET', path, expected={200})
    return client._json_object(response)


def verify(client, folder, manifest):
    if get(client, '/v1/operations/settings/models') != manifest['models']:
        raise ValueError('Configured model drift; no new admission')
    for path, expected in manifest['resources'].items():
        if digest(encoded(get(client, path))) != expected:
            raise ValueError('Pinned resource drift: ' + path)
    for name in ['recipe.py', 'native.py']:
        if digest(Path(__file__).with_name(name).read_bytes()) != manifest['implementation'][name]:
            raise ValueError('Frozen qualification implementation drift')
    if digest((folder/'cases/private-rubric.json').read_bytes()) != manifest['privateRubricSHA256']:
        raise ValueError('Private rubric drift')
    for case in manifest['cases'].values():
        for item in case['inputs'].values():
            if digest(Path(item['path']).read_bytes()) != item['sha256']:
                raise ValueError('Exact input drift')


def command(client, folder, family, experiment, kind):
    current, tag = client.experiment(experiment['experimentId'])
    body = {'kind': kind}
    if kind != 'prepare':
        body['planSha256'] = current['planSha256']
    receipt, _ = client.command(current['experimentId'], body,
        key='v542-' + family + '-' + kind, etag=tag)
    save(folder/(family+'-'+kind+'-receipt.json'), receipt)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        current, _ = client.experiment(experiment['experimentId'])
        if kind == 'prepare' and current['state'] == 'ready':
            return current
        if kind != 'prepare' and current['state'] in {'running', 'settling', 'finished'}:
            return current
        if current['state'] in {'cancelled', 'failed'} or (kind=='prepare' and current['state']=='draft' and current.get('diagnostics')):
            raise ValueError('Native command did not reach expected state')
        time.sleep(1)
    raise TimeoutError('Native command deadline; reconcile retained receipt')


def prepare(client, args):
    from recipe import materialize, TRUTH
    folder = args.folder
    if (folder/'manifest.json').exists():
        raise ValueError('Frozen manifest exists; do not prepare another experiment')
    cases = materialize(folder/'cases')
    project = client.create_evaluation_project(name='Skill adaptation qualification 20261209',
        description='Synthetic passive chain/patch cases; identical arms are repeated observations, not an A/B quality claim.',
        idempotency_key='v542-skill-qualification-project')
    save(folder/'project.json', project)
    pid = project['projectId']
    models = get(client, '/v1/operations/settings/models')
    resources = {}
    for family in ['chain', 'patch']:
        path = '/v1/workflows/v542-'+family+'-qualification/versions/1'
        value = get(client, path)
        save(folder/(family+'-workflow.json'), value)
        resources[path] = digest(encoded(value))
    skills = {}
    for name in ['vulnerability-chaining', 'patch-diff-research', 'source-review-evidence']:
        path = '/v1/artifacts/skills/'+name+'/metadata'
        meta = get(client, path)
        resources[path] = digest(encoded(meta))
        skills[name] = meta['artifact']
    label = '/v1/operations/runtime-labels/planner-worker-stress-debug'
    resources[label] = digest(encoded(get(client, label)))
    release = json.loads((args.demo/'current/manifest.json').read_text())
    trace = Path(release['debug_receiver']['evidenceRoot'])
    if (trace/'collector-gap').exists():
        raise ValueError('Collector gap before execution')
    source = {'system':'contractor-synthetic-fixtures', 'id':'v542-skills-20261209',
              'revision':'1', 'sourceSha256':digest(encoded(cases))}
    native = {'chain':[], 'patch':[]}
    for key, case in cases.items():
        refs = {}
        for role, item in case['inputs'].items():
            ref = client.put_exact_project_artifact(pid, namespace='eval-material',
                name=key+'-'+role, media_type=item['mediaType'], data=Path(item['path']).read_bytes())
            refs[role] = {'scope':'project', 'scopeId':pid, **ref,
                         'sha256':item['sha256'], 'mediaType':item['mediaType'], 'sizeBytes':item['sizeBytes']}
            item['artifact'] = ref
        native[case['family']].append({'id':key, 'task':{'kind':'workflow',
            'objective':'Review the supplied synthetic evidence and report what is established, missing or incompatible. Compare source sides and assess independent variants where present.',
            'parameters':{}}, 'inputs':refs, 'requires':['input.artifact@1'], 'outputs':{}, 'source':source})
    experiments = {}
    for family, rows in native.items():
        data = client.import_dataset(pid, {'datasetId':'v542-'+family, 'name':'V542 '+family+' synthetic cases',
            'source':source, 'privateChecks':[{'id':'content-review','revision':'v542-r1','rubric':'Distinguish evidence-supported composition/delta from missing premises, incompatible state and unsupported execution claims. Expectations are synthetic; human review remains pending.','expected':{r['id']:TRUTH[r['id']] for r in rows}}], 'cases':rows}, key='v542-'+family+'-dataset-r2')
        save(folder/(family+'-dataset.json'), data)
        roles = list(rows[0]['inputs'])
        variants = [{'id':arm, 'kind':'workflow', 'selector':'v542-'+family+'-qualification@1',
            'runtimeLabels':['planner-worker-stress-debug'], 'inputMapping':{r:r for r in roles},
            'outputMapping':{}, 'parameters':({'objective':'$task.objective'} if family=='patch' else {})}
            for arm in ['repeat-a', 'repeat-b']]
        draft = {'dataset':{'id':data['datasetId'], 'revision':data['revision']},
            'caseIds':[r['id'] for r in rows], 'variants':variants, 'repetitions':1,
            'order':{'kind':'alternating'}, 'checks':[{'id':'content-review', 'evaluator':'human-review@1',
                'rubricRevision':'v542-r1', 'required':True}, {'id':'report-present','evaluator':'required-artifact@1','parameters':{'output':'report'},'required':True}],
            'comparison':{'baseline':'repeat-a', 'candidate':'repeat-b', 'requiredEqual':['source','tasks'],
                'allowedDifferences':[], 'gates':{'minCandidateEndToEndPass':1, 'maxQualityDrop':0}},
            'budgets':{'maxMembers':2*len(rows), 'maxInFlight':4, 'wallMs':14400000,
                       'maxObservedTotalTokens':12000000}}
        receipt, _ = client.create_native(pid, {'name':'V542 '+family+' identical-arm qualification',
            'controlMode':'server', 'draft':draft}, key='v542-'+family+'-experiment-r2')
        save(folder/(family+'-create.json'), receipt)
        ready = command(client, folder, family, receipt, 'prepare')
        save(folder/(family+'-prepared.json'), ready)
        experiments[family] = {'experimentId':ready['experimentId'], 'planSha256':ready['planSha256'],
                               'expectedMembers':ready['expectedMembers']}
    manifest = {'schema':'v542-skill-qualification/v1', 'api':args.api, 'projectId':pid,
        'experiments':experiments, 'cases':cases, 'skills':skills, 'models':models,
        'resources':resources, 'concurrency':4, 'traceDirectory':str(trace),
        'implementation':{n:digest(Path(__file__).with_name(n).read_bytes()) for n in ['recipe.py','native.py']},
        'privateRubricSHA256':digest((folder/'cases/private-rubric.json').read_bytes()),
        'interpretation':'Identical arms; two observations per case; no baseline Skill comparison or human verdict supplied.'}
    save(folder/'manifest.json',manifest)
    verify(client,folder,manifest)
    print('Frozen 18 native members, concurrency 4; zero model calls during preparation')


def pilot(client, folder, manifest):
    verify(client,folder,manifest)
    case = manifest['cases']['c01']
    ref = case['inputs']['findings']['artifact']
    run = client.create_project_run(manifest['projectId'], workflow='v542-chain-qualification@1',
        parameters={}, artifacts={'findings':ref}, runtime_labels=['planner-worker-stress-debug'],
        labels={'purpose':'eval'}, idempotency_key='v542-debug-pilot')
    save(folder/'pilot-receipt.json',run)
    final = client.wait_for_run(run['runId'],timeout=3600,poll_interval=3)
    save(folder/'pilot-final.json',final)
    deadline = time.monotonic()+60
    trace = Path(manifest['traceDirectory'])/'traces'/run['runId']
    while time.monotonic()<deadline and not list(trace.glob('*.json')):
        time.sleep(1)
    if final['state']!='succeeded' or not final['deletable'] or not list(trace.glob('*.json')):
        raise ValueError('Pilot execution/release/debug unavailable; no formal dispatch')
    save(folder/'pilot-debug.json',{'runId':run['runId'],'state':final['state'],
        'deletable':final['deletable'],'files':[{ 'name':p.name,'sha256':digest(p.read_bytes()),
        'bytes':p.stat().st_size}for p in sorted(trace.glob('*.json'))]})
    print('Separate pilot succeeded and released; actual debug trace files received')


def start(client, folder, manifest, family):
    verify(client,folder,manifest)
    if not (folder/'pilot-debug.json').exists():
        raise ValueError('Verified pilot debug receipt required')
    result=command(client,folder,family,manifest['experiments'][family],'start')
    save(folder/(family+'-started.json'),result)
    print('Native coordinator started',family,'with frozen concurrency 4')


def collect(client, folder, manifest, family):
    verify(client,folder,manifest)
    experiment = manifest['experiments'][family]['experimentId']
    current,_=client.experiment(experiment)
    save(folder/(family+'-current.json'),current)
    rows=client._list_collection('/v1/eval-experiments/'+experiment+'/members')
    save(folder/(family+'-members.json'),rows)
    records=[]
    for row in rows:
        member=row['member']; execution=row.get('execution')
        record={'member':member,'native':row}
        if execution and execution.get('ref'):
            rid=execution['ref']['id'];run=client.get_run(rid);record['run']=run
            if run['deletable']:
                target=folder/'reports'/member['caseId']/member['variantId'];target.mkdir(parents=True,exist_ok=True)
                if 'report'in run['outputs']:
                    raw=client.download_output(rid,'report');(target/'report.md').write_bytes(raw)
                    record['report']={'path':str(target/'report.md'),'sha256':digest(raw)}
                forks={}
                for name in (['vulnerability-chaining']if family=='chain'else['patch-diff-research','source-review-evidence']):
                    try:
                        meta=client.get_run_artifact_metadata(rid,'skills',name)['artifact']
                        payload=client.download_run_artifact(rid,'skills',name,revision=meta['revision'])
                        forks[name]={'artifact':meta,'sha256':digest(payload)}
                    except Exception as error:
                        forks[name]={'unavailable':type(error).__name__}
                record['skillForks']=forks
                trace=Path(manifest['traceDirectory'])/'traces'/rid
                record['traces']=[{'name':p.name,'sha256':digest(p.read_bytes()),'bytes':p.stat().st_size}
                                 for p in sorted(trace.glob('*.json'))]
                record['cost']=get(client,'/v1/runs/'+rid+'/llm-cost')
        records.append(record)
    save(folder/(family+'-records.json'),records)
    print(json.dumps({'family':family,'nativeState':current['state'],'expected':len(rows),
        'released':sum(bool(x.get('run',{}).get('deletable'))for x in records)}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['prepare','pilot','start','collect'])
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--api',default='http://127.0.0.1:8080')
    p.add_argument('--token-file',type=Path,required=True)
    p.add_argument('--playground',type=Path,required=True)
    p.add_argument('--demo',type=Path)
    p.add_argument('--family',choices=['chain','patch'])
    args=p.parse_args();args.folder.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.playground/'evals/src'))
    from playground_evals.managed import ManagedClient
    with ManagedClient(args.api,args.token_file.read_text().strip()) as client:
        if args.phase=='prepare':prepare(client,args)
        else:
            manifest=json.loads((args.folder/'manifest.json').read_text())
            if args.phase=='pilot':pilot(client,args.folder,manifest)
            elif args.phase=='start':start(client,args.folder,manifest,args.family)
            else:collect(client,args.folder,manifest,args.family)

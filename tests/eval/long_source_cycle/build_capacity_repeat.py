"""Author new research identities with exactly fourfold auxiliary output capacity."""
import copy
from pathlib import Path

import yaml

from build_catalog import ROOT

BASE = ROOT / 'configs/evals/long-source-cycle'
OUTPUT = ROOT / 'configs/evals/long-source-cycle-budget32k'
POLICY = 'eval_long_source_compactor_32k'


def write(folder, name, document):
    path = OUTPUT / folder / (name + '.yaml')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True))


def build():
    write('model-policies', POLICY, {
        'apiVersion': 'contractor/v1alpha1', 'kind': 'ModelPolicy',
        'metadata': {'name': POLICY, 'version': '1'},
        'spec': {
            'contextWindowTokens': 262144, 'maxModelCalls': 1, 'maxOutputTokens': 32768,
            'maxTotalTokens': 1500000,
            'model': 'lm_studio/qwen4-35b-a3b-abliterated@5b575331d2f5ddf4/compactor-model',
            'temperature': 0.6,
        },
    })
    for arm in ('control', 'candidate'):
        profile = yaml.safe_load((BASE / 'audit-profiles' / f'eval-long-source-{arm}.yaml').read_text())
        profile['metadata']['name'] = f'eval-long-source32k-{arm}'
        for role in ('check', 'generate'):
            old_name = f'eval-long-source-{arm}-{role}'
            workflow = yaml.safe_load((BASE / 'workflows' / (old_name + '.yaml')).read_text())
            new_name = f'eval-long-source32k-{arm}-{role}'
            workflow['metadata']['name'] = new_name
            workflow['spec']['executionConfig']['workers']['compactorModelPolicy'] = POLICY + '@1'
            profile['spec']['workflows'][role]['ref'] = new_name + '@1'
            write('workflows', new_name, workflow)
        write('audit-profiles', profile['metadata']['name'], profile)
        smoke = copy.deepcopy(profile)
        smoke['metadata']['name'] += '-smoke'
        smoke['spec']['limits'].update(max_tasks=7, max_submitted_runs=7,
                                       max_tasks_per_iteration=7, max_iterations=1)
        write('audit-profiles', smoke['metadata']['name'], smoke)


if __name__ == '__main__':
    build()

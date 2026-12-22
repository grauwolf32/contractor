"""Shared, read-only tracker validation for Taskline and taskctl."""
from datetime import date, datetime
import hashlib
import math
from pathlib import Path
import re
import subprocess

import yaml

import versioned_tasks

VERSIONED = 'versioned-tasks-v1'
FORMATS = {'file-tasks-v1', VERSIONED}

ID_PATTERN = r'[A-Z][A-Z0-9]*-[0-9]{3,}'
HASH = r'(?:[0-9a-f]{40}|[0-9a-f]{64})'
STATUSES = {'pending', 'in_progress', 'deferred', 'completed', 'archived'}
KINDS = {'feature', 'defect', 'chore'}
PRIORITIES = {'P0', 'P1', 'P2', 'P3'}
MAX_FILES = 20000
MAX_BYTES = 1024 * 1024
MAX_TOTAL = 64 * 1024 * 1024


class Invalid(ValueError):
    pass


class UniqueLoader(getattr(yaml, 'CSafeLoader', yaml.SafeLoader)):
    pass


class VersionedLoader(UniqueLoader):
    """Native free-form metadata includes numeric keys such as HTTP status codes."""


def unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if isinstance(loader, VersionedLoader) and type(key) in (int, float) and (
                type(key) is int or math.isfinite(key)):
            key = str(key)
        if not isinstance(key, str) or key in result:
            raise Invalid('YAML mapping keys must be unique strings')
        result[key] = loader.construct_object(value_node, deep=True)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def load(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise Invalid(f'{path.name}: expected a regular YAML file up to 1 MiB')
    return parse(path, path.read_text(encoding='utf-8'))


def parse(path, raw, *, versioned=False):
    try:
        data = yaml.load(raw, Loader=VersionedLoader if versioned else UniqueLoader)
    except (OSError, UnicodeError, yaml.YAMLError, RecursionError, ValueError) as exc:
        raise Invalid(f'{path.name}: invalid YAML: {exc}') from exc
    if not isinstance(data, dict):
        raise Invalid(f'{path.name}: expected a YAML mapping')
    return data


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def dated(value):
    try:
        date.fromisoformat(str(value))
        return True
    except ValueError:
        return False


def assignee(task):
    return task.get('assignee', task.get('owner'))


def test_type(test):
    """Recognize common metadata-only gates even if mistakenly tagged behavioral."""
    def structural(part):
        args = [word for word in part.split() if not re.match(r'^[A-Za-z_][A-Za-z_0-9]*=', word)]
        if not args:
            return False
        if args[0] == 'make':
            return len(args) > 1 and set(args[1:]) <= {'tasks-check', 'tasks-backlog', 'spec-check'}
        for i, word in enumerate(args):
            name = Path(word).name
            if name in ('check_spec.py', 'check_tasks.py') or (name in ('taskctl', 'taskctl.py') and
                                           args[i+1:i+2] in (['validate'], ['backlog'])):
                return True
        return False

    parts = re.split(r'&&|;|\n', test['command'].strip())
    if all(structural(part) for part in parts if part.strip()):
        return 'structural'
    return test.get('type', 'behavioral')


def validate_extras(task, tag, check, legacy):
    for key in ('owner', 'assignee'):
        if key in task:
            check(nonempty(task[key]), f'{tag}: invalid {key}')
    if 'owner' in task and 'assignee' in task:
        check(task['owner'] == task['assignee'], f'{tag}: conflicting owner and assignee')
    if task.get('status') == 'in_progress':
        check(nonempty(assignee(task)), f'{tag}: in_progress requires assignee')
    paths = task.get('affected_paths', [])
    check(isinstance(paths, list) and len(paths) <= 100 and all(
        nonempty(p) and len(p) <= 500 and not p.startswith('/') and '\\' not in p
        and not any(part in ('', '.', '..') for part in p.split('/'))
        and not any(ord(c) < 32 for c in p) for p in paths),
        f'{tag}: affected_paths must be relative path patterns')
    progress = task.get('progress', {})
    check(isinstance(progress, dict), f'{tag}: progress must be a mapping')
    if isinstance(progress, dict):
        for key in ('completed', 'remaining', 'blockers', 'artifacts'):
            values = progress.get(key, [])
            check(isinstance(values, list) and all(nonempty(v) for v in values),
                  f'{tag}: progress.{key} must be a list of strings')
        if 'next_action' in progress:
            check(nonempty(progress['next_action']), f'{tag}: invalid progress.next_action')
        if 'updated_at' in progress:
            try:
                stamp = datetime.fromisoformat(str(progress['updated_at']).replace('Z', '+00:00'))
                check(stamp.tzinfo is not None, f'{tag}: progress.updated_at needs timezone')
            except ValueError:
                check(False, f'{tag}: invalid progress.updated_at')
    if task.get('kind') == 'defect' and task.get('status') == 'completed' and not legacy:
        completion = task.get('completion')
        regression = completion.get('regression') if isinstance(completion, dict) else None
        check(isinstance(regression, dict) and all(nonempty(regression.get(k)) for k in ('before', 'after')),
              f'{tag}: defect needs observed completion.regression.before and after')


def validate_plan(task, tag, check, legacy=False):
    scope = task.get('scope')
    check(isinstance(scope, dict) and all(isinstance(scope.get(k), list) and all(nonempty(x) for x in scope[k]) for k in ('in', 'out')) and bool(scope['in']), f'{tag}: scope needs nonempty in and an out list')
    criteria = task.get('acceptance_criteria')
    check(isinstance(criteria, list) and bool(criteria), f'{tag}: acceptance_criteria must be a nonempty list')
    ids, functional = set(), set()
    for criterion in criteria if isinstance(criteria, list) else []:
        valid = isinstance(criterion, dict) and nonempty(criterion.get('id')) and (nonempty(criterion.get('text')) or all(nonempty(criterion.get(k)) for k in ('given', 'when', 'then')))
        check(valid, f'{tag}: each acceptance criterion needs id and text or given/when/then')
        if valid:
            check(criterion['id'] not in ids, f'{tag}: duplicate acceptance id')
            ids.add(criterion['id'])
            check(criterion.get('type', 'behavioral') in ('behavioral', 'structural'),
                  f'{tag}: invalid criterion type')
            if criterion.get('type') != 'structural':
                functional.add(criterion['id'])
    tests = task.get('tests')
    check(isinstance(tests, list) and bool(tests), f'{tag}: tests must be a nonempty list')
    commands, covered, observed = set(), set(), set()
    for test in tests if isinstance(tests, list) else []:
        covers = test.get('covers', []) if isinstance(test, dict) else None
        valid = (isinstance(test, dict) and nonempty(test.get('command')) and isinstance(covers, list)
                 and (bool(covers) or test.get('type') == 'structural') and all(nonempty(x) for x in covers))
        check(valid, f'{tag}: tests need a command and covers unless structural')
        if valid:
            check(test['command'] not in commands, f'{tag}: duplicate test command')
            check(test.get('type', 'behavioral') in ('structural', 'behavioral', 'manual'),
                  f'{tag}: invalid test type')
            if test_type(test) in ('behavioral', 'manual'):
                observed.update(covers)
            commands.add(test['command'])
            covered.update(covers)
    check(covered == ids, f'{tag}: test covers must match all declared acceptance ids')
    if not legacy:
        check(functional <= observed, f'{tag}: behavioral or manual test missing for {sorted(functional - observed)}')
    return commands


def needs_decision(task):
    context = task.get('context')
    return isinstance(context, dict) and bool(context.get('decision_needed'))


def versioned_blockers(task):
    """Tell the queue about issues that would prevent adopting an existing plan."""
    issues = []
    if needs_decision(task):
        issues.append('decision_needed')
    if not task.get('taskline'):
        def check(condition, message):
            if not condition:
                issues.append(message)
        validate_plan(task, task['id'], check)
    return issues


def existing_commits(root, hashes):
    if not hashes:
        return set()
    result = subprocess.run(['git', '-C', str(root), 'cat-file', '--batch-check=%(objectname) %(objecttype)'],
                            input='\n'.join(sorted(hashes)) + '\n', text=True, capture_output=True)
    return {line.split()[0] for line in result.stdout.splitlines()
            if line.endswith(' commit')} if not result.returncode else set()


def baseline_files(root, execution):
    """Only unchanged historical blobs can retain the pre-typed evidence format."""
    if not isinstance(execution, dict) or 'legacy_completed_at' not in execution:
        return {}
    commit = execution['legacy_completed_at']
    if not isinstance(commit, str) or not re.fullmatch(HASH, commit):
        raise Invalid('index.yml: legacy_completed_at must be a full Git commit')
    tree = subprocess.run(['git', '-C', str(root), 'ls-tree', '-z', commit, '--', 'done/'],
                          capture_output=True)
    if tree.returncode:
        raise Invalid('index.yml: cannot read legacy_completed_at')
    blobs = {}
    for entry in tree.stdout.split(b'\0'):
        if entry:
            meta, name = entry.split(b'\t', 1)
            if meta.startswith(b'100') and b' blob ' in meta:
                blobs[name.decode()] = meta.split()[-1].decode()
    return blobs


def unchanged(raw, oid):
    if not oid:
        return False
    data = raw.encode()
    digest = hashlib.sha1 if len(oid) == 40 else hashlib.sha256
    return digest(b'blob %d\0' % len(data) + data).hexdigest() == oid


def validate(root, records=None):
    """Validate files on disk or a projected snapshot {absolute_path: YAML text}."""
    root = Path(root).resolve()
    policy = load(root / 'index.yml')
    if not isinstance(policy.get('tracker_format'), str) or policy['tracker_format'] not in FORMATS:
        raise Invalid('Expected tracker_format: file-tasks-v1 or versioned-tasks-v1. Use the existing project tools.')
    native = versioned_tasks.read_policy(root, policy) if policy['tracker_format'] == VERSIONED else None
    errors = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    check(nonempty((policy.get('project') or {}).get('name')) if isinstance(policy.get('project'), dict) else False,
          'index.yml: project.name is required')
    execution = policy.get('execution_policy')
    require_commit = execution.get('require_implementation_commit') if isinstance(execution, dict) else None
    check(isinstance(require_commit, bool), 'index.yml: require_implementation_commit must be boolean')
    if isinstance(policy.get('project'), dict) and 'id_prefix' in policy['project']:
        prefix = policy['project']['id_prefix']
        check(isinstance(prefix, str) and re.fullmatch('[A-Z][A-Z0-9]*', prefix), 'index.yml: invalid project.id_prefix')
    legacy_files = {} if native else baseline_files(root, execution)
    commits = {}
    if native:
        native_milestones = {m['id'] for m in policy['milestones']}
        epics = native.epics
        errors.extend(versioned_tasks.check_templates(root))
    else:
        catalog = load(root / 'epics.yml').get('epics')
        check(isinstance(catalog, list), 'epics.yml: epics must be a list')
        epics = set()
        for epic in catalog if isinstance(catalog, list) else []:
            valid = isinstance(epic, dict) and all(nonempty(epic.get(k)) for k in ('id', 'title', 'scope'))
            check(valid, 'epics.yml: each epic needs id, title and scope')
            if valid:
                check(epic['id'] not in epics, f"duplicate epic: {epic['id']}")
                epics.add(epic['id'])
    done = root / 'done'
    if done.is_symlink():
        raise Invalid('done/ must not be a symlink')
    if records is None:
        paths = sorted(p for folder in (root, done) for p in folder.glob('*')
                       if p.suffix in {'.yml', '.yaml'} and p.name not in {'index.yml', 'epics.yml'})
    else:
        paths = sorted(records)
    if len(paths) > MAX_FILES:
        raise Invalid('too many tasks: maximum 20,000 files')
    tasks = {}
    total = 0
    for path in paths:
        if records is None:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
                raise Invalid(f'{path.name}: expected a regular YAML file up to 1 MiB')
            raw = path.read_bytes().decode('utf-8')
        else:
            raw = records[path]
        size = len(raw.encode('utf-8'))
        if size > MAX_BYTES:
            raise Invalid(f'{path.name}: file exceeds 1 MiB')
        total += size
        if total > MAX_TOTAL:
            raise Invalid('task YAML exceeds 64 MiB')
        task = parse(path, raw, versioned=bool(native))
        tag = str(path.relative_to(root))
        task_id = task.get('id')
        pattern = versioned_tasks.TASK_ID if native else ID_PATTERN
        valid_id = isinstance(task_id, str) and re.fullmatch(pattern, task_id)
        check(valid_id, f'{tag}: invalid task id')
        if not valid_id:
            continue
        check(task_id not in tasks, f'{tag}: duplicate id {task_id}')
        if task_id in tasks:
            continue
        tasks[task_id] = (path, task)
        check(path.stem == task_id.lower() or path.stem.startswith(task_id.lower() + '-'), f'{tag}: filename must start with lowercase task id')
        for field in ('title', 'goal', 'epic'):
            check(nonempty(task.get(field)), f'{tag}: {field} must be nonempty text')
        check(task.get('schema_version') == '1.0', f'{tag}: schema_version must be "1.0"')
        status = task.get('status')
        deps = task.get('depends_on')
        valid_deps = isinstance(deps, list) and all(isinstance(dep, str) for dep in deps)
        check(valid_deps and len(deps) == len(set(deps)), f'{tag}: depends_on must be unique task ids')
        if native:
            check(nonempty(task.get('milestone')), f'{tag}: milestone is required')
            check(isinstance(task.get('taskline', False), bool), f'{tag}: invalid taskline flag')
            # Historical records have project-specific progress and evidence.
            # Claims and creation opt into structured checks without a mass rewrite.
            if not task.get('taskline') and not any(k in task for k in ('owner', 'assignee', 'affected_paths')):
                continue
            check(nonempty(task.get('milestone')) and task['milestone'] in native_milestones,
                  f'{tag}: undeclared milestone')
            if status == 'in_progress':
                check(not needs_decision(task), f'{tag}: resolve context.decision_needed first')
        else:
            check(isinstance(status, str) and status in STATUSES, f'{tag}: invalid status')
        check(isinstance(task.get('kind'), str) and task['kind'] in KINDS, f'{tag}: invalid kind')
        check(isinstance(task.get('priority'), str) and task['priority'] in PRIORITIES, f'{tag}: invalid priority')
        check(isinstance(task.get('epic'), str) and task['epic'] in epics, f'{tag}: undeclared epic')
        check((path.parent == done) == (status in ('completed', 'archived')), f'{tag}: status does not match open/done location')
        legacy = status == 'completed' and unchanged(raw, legacy_files.get(tag))
        validate_extras(task, tag, check, legacy)
        commands = validate_plan(task, tag, check, legacy)
        if status in ('deferred', 'archived'):
            disposition = task.get('disposition')
            valid = isinstance(disposition, dict) and all(nonempty(disposition.get(k)) for k in ('reason', 'reopen_when')) and dated(disposition.get('date')) and isinstance(disposition.get('previous_status'), str) and disposition['previous_status'] in STATUSES
            check(valid, f'{tag}: disposition needs reason, date, previous_status and reopen_when')
        if status == 'completed':
            completion = task.get('completion')
            valid = isinstance(completion, dict) and nonempty(completion.get('summary')) and dated(completion.get('verified_at')) and isinstance(completion.get('tests'), list)
            check(valid, f'{tag}: completion needs summary, verified_at and test evidence')
            results = {}
            for result in completion['tests'] if valid else []:
                valid_result = isinstance(result, dict) and nonempty(result.get('command')) and result.get('result') == 'passed' and nonempty(result.get('evidence'))
                check(valid_result, f'{tag}: every completion test needs passed result and actual evidence')
                if valid_result:
                    check(result['command'] not in results, f'{tag}: duplicate completion test')
                    results[result['command']] = result
            check(set(results) == commands, f'{tag}: completion evidence must cover exactly the declared commands')
            if require_commit and not native:
                commit = task.get('implementation_commit')
                valid_hash = isinstance(commit, str) and re.fullmatch(HASH, commit)
                check(valid_hash, f'{tag}: full implementation_commit required')
                if valid_hash:
                    commits[tag] = commit
    if native:
        errors.extend(versioned_tasks.validate(versioned_tasks.records(root, tasks), native))
    found = existing_commits(root, set(commits.values()))
    for tag, commit in commits.items():
        check(commit in found, f'{tag}: implementation_commit is not an existing commit')
    for task_id, (_, task) in tasks.items():
        for dep in task.get('depends_on', []) if isinstance(task.get('depends_on'), list) else []:
            if not isinstance(dep, str):
                continue
            check(dep in tasks, f'{task_id}: unknown dependency {dep}')
            if dep in tasks and task.get('status') in ('in_progress', 'completed'):
                check(tasks[dep][1].get('status') == 'completed', f'{task_id}: dependency {dep} is not completed')
        if 'introduced_by' in task:
            check(isinstance(task['introduced_by'], str) and task['introduced_by'] in tasks and task['introduced_by'] != task_id, f'{task_id}: introduced_by must name another known task')
    # Iterative DFS avoids overflowing the Python stack on large task chains.
    colors = {}
    for task_id in tasks:
        stack = [(task_id, False)]
        while stack:
            node, leaving = stack.pop()
            if leaving:
                colors[node] = 2
                continue
            if colors.get(node) == 2:
                continue
            if colors.get(node) == 1:
                check(False, f'dependency cycle involving {node}')
                continue
            colors[node] = 1
            stack.append((node, True))
            deps = tasks[node][1].get('depends_on')
            for dep in reversed(deps if isinstance(deps, list) else []):
                if isinstance(dep, str) and dep in tasks:
                    stack.append((dep, False))
    if native:
        if errors:
            raise Invalid('\n'.join(errors))
        return tasks
    milestones = policy.get('milestones')
    check(isinstance(milestones, list), 'index.yml: milestones must be a list')
    milestone_definitions = {}
    for milestone in milestones if isinstance(milestones, list) else []:
        valid = isinstance(milestone, dict) and all(nonempty(milestone.get(k)) for k in ('id', 'epic', 'outcome', 'exit_task'))
        check(valid, 'index.yml: milestone needs id, epic, outcome and exit_task')
        if valid:
            check(milestone['id'] not in milestone_definitions, 'index.yml: duplicate milestone')
            milestone_definitions[milestone['id']] = milestone
            check(milestone['epic'] in epics, f"{milestone['id']}: unknown epic")
            check(milestone['exit_task'] in tasks, f"{milestone['id']}: unknown exit_task")
            if milestone['exit_task'] in tasks:
                exit_task = tasks[milestone['exit_task']][1]
                check(exit_task.get('epic') == milestone['epic'], f"{milestone['id']}: exit_task epic must match milestone epic")
                check(exit_task.get('milestone') == milestone['id'], f"{milestone['id']}: exit_task must belong to this milestone")
    for task_id, (_, task) in tasks.items():
        if 'milestone' in task:
            known = isinstance(task['milestone'], str) and task['milestone'] in milestone_definitions
            check(known, f'{task_id}: undeclared milestone')
            if known:
                check(task.get('epic') == milestone_definitions[task['milestone']]['epic'], f'{task_id}: task epic must match milestone epic')
    if errors:
        raise Invalid('\n'.join(errors))
    return tasks

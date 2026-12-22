#!/usr/bin/env python3
"""Manage opted-in Taskline projects. Never execute commands in a task."""
import argparse
import json
import os
from pathlib import Path
import sys

from coordination import Registry, suggest_for, writing
from task_queue import Queue
from task_rules import Invalid, KINDS, PRIORITIES, VERSIONED, load, test_type, validate
from task_views import backlog, previous, publish


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    def command(name, help_text, *, key=False, agent=False):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument('--tasks', type=Path, default=Path('tasks'))
        sub.add_argument('--json', action='store_true', help='Machine-readable output')
        if key:
            sub.add_argument('id')
        if agent:
            sub.add_argument('--agent', default=os.getenv('TASKLINE_AGENT'),
                             help='Responsible agent. Defaults to TASKLINE_AGENT or current branch')
        return sub

    command('validate', 'Validate metadata and commit evidence')
    command('backlog', 'Validate and regenerate the backlog').add_argument(
        '--check', action='store_true', help='Only compare the generated view')
    command('active', 'Show assigned work').add_argument('--all-worktrees', action='store_true')
    for name, description in [('ready', 'List ready tasks in suggested order'),
                              ('next', 'Suggest one ready task without claiming it'),
                              ('blocked', 'Show pending work and its blockers'),
                              ('critical-path', 'Longest unfinished dependency chain by task count'),
                              ('stats', 'Queue counts and critical path')]:
        command(name, description)
    command('explain', 'Explain readiness, impact and path conflicts', key=True)
    command('resume', 'Recover current task, context and last checkpoint', key=True)
    new = command('new', 'Create and reserve a pending task')
    new.add_argument('--from-file', type=Path, help='Filled YAML template. Empty id is allocated')
    new.add_argument('--id')
    new.add_argument('--prefix')
    new.add_argument('--kind', choices=sorted(KINDS))
    new.add_argument('--priority', choices=sorted(PRIORITIES))
    for field in ('epic', 'title', 'goal', 'milestone'):
        new.add_argument('--' + field)
    for field in ('criterion', 'test', 'manual', 'depends-on', 'affected-path'):
        new.add_argument('--' + field, action='append')
    command('claim', 'Claim a ready task', key=True, agent=True)
    command('release', 'Return your task to pending', key=True, agent=True)
    checkpoint = command('checkpoint', 'Update only the specified progress fields', key=True, agent=True)
    checkpoint.add_argument('--from-file', type=Path, help='YAML progress fields')
    checkpoint.add_argument('--next-action')
    for field in ('completed', 'remaining', 'artifact', 'blocker'):
        checkpoint.add_argument('--' + field, action='append')
    checkpoint.add_argument('--clear-blockers', action='store_true')
    for name, description in [('verify', 'Check proposed completion metadata without writing'),
                              ('complete', 'Record verified delivery and move to done/')]:
        sub = command(name, description, key=True, agent=True)
        sub.add_argument('--evidence', required=True, type=Path, help='YAML containing the completion mapping')
        sub.add_argument('--commit', help='Full implementation commit hash')
    return parser.parse_args()


def new_task(args):
    data = load(args.from_file) if args.from_file else {}
    if data.get('status', 'pending') != 'pending' or any(k in data for k in (
            'assignee', 'owner', 'completion', 'implementation_commit', 'disposition')):
        raise Invalid('Start from an unassigned pending template')
    for field in ('kind', 'priority', 'epic', 'title', 'goal', 'milestone', 'id'):
        if getattr(args, field) is not None:
            data[field] = getattr(args, field)
    for field in ('epic', 'title', 'goal'):
        if not data.get(field):
            if not sys.stdin.isatty() or args.json:
                raise Invalid(f'Provide --{field} or --from-file')
            data[field] = input(field + ': ')
    data.setdefault('schema_version', '1.0')
    data.setdefault('kind', 'feature')
    data.setdefault('priority', 'P2')
    data.setdefault('status', 'pending')
    data.setdefault('context', {'specification': []})
    data.setdefault('scope', {'in': [data['goal']], 'out': []})
    data.setdefault('depends_on', [])
    if args.depends_on:
        data['depends_on'] = args.depends_on
    if args.affected_path:
        data['affected_paths'] = args.affected_path
    if not args.from_file and not args.json and sys.stdin.isatty():
        args.criterion = args.criterion or [input('Observable criterion: ')]
        if not args.test and not args.manual:
            args.test = [input('Test command: ')]
    if args.criterion:
        data['acceptance_criteria'] = [{'id': f'A{i}', 'text': text} for i, text in enumerate(args.criterion, 1)]
    if args.test or args.manual:
        criteria = data.get('acceptance_criteria', [])
        if not isinstance(criteria, list) or not all(isinstance(c, dict) and 'id' in c for c in criteria):
            raise Invalid('Expected a list of criteria with IDs')
        covers = [c['id'] for c in criteria]
        data['tests'] = [{'command': cmd, 'type': kind, 'covers': list(covers)}
                         for kind, commands in [('behavioral', args.test), ('manual', args.manual)]
                         for cmd in commands or []]
        for test in data['tests']:
            test['type'] = test_type(test)
    return data


def write_task(args, root):
    # Read-only validation and planning also work without ruamel.yaml.
    import storage
    from task_actions import mutate, snapshot
    data = new_task(args) if args.command == 'new' else None
    with writing(root):
        policy, records, tasks, paths = snapshot(root)
        registry = Registry(root)
        if args.command == 'new':
            registry.scan(tasks, ids=True)
            if not data.get('id'):
                project = policy.get('project')
                if not isinstance(project, dict):
                    raise Invalid('index.yml: missing project')
                data['id'] = suggest_for(registry.reserved, policy, args.prefix)
            return mutate(root, records, tasks, registry=registry, create=data)
        if args.id not in tasks:
            raise Invalid(f'Unknown task {args.id}')
        task, path = tasks[args.id], paths[args.id]
        actor = args.agent
        if not actor and registry.repo:
            actor = registry.git('branch', '--show-current').strip()
        if args.command == 'claim':
            if task['status'] != 'pending':
                raise Invalid('Claim only pending tasks')
            fields = {'status': 'in_progress'}
        elif args.command == 'release':
            if task['status'] != 'in_progress':
                raise Invalid('Release only in_progress tasks')
            fields = {'status': 'pending'}
        elif args.command == 'checkpoint':
            progress = load(args.from_file) if args.from_file else {}
            for name in ('completed', 'remaining', 'next_action', 'blocker', 'artifact'):
                value = getattr(args, name)
                if value is not None:
                    progress[name + 's' if name in ('artifact', 'blocker') else name] = value
            if args.clear_blockers:
                progress['blockers'] = []
            fields = {'progress': progress}
        else:
            fields = {'status': 'completed', 'completion': load(args.evidence)}
            if args.commit:
                fields['implementation_commit'] = args.commit
        item = {'file': str(path.relative_to(root)), 'data': task}
        return mutate(root, records, tasks, item=item, expected=storage.task_version(records[path]),
                      fields=fields, actor=actor, registry=registry, dry_run=args.command == 'verify')


def run(args):
    root, cmd = args.tasks.resolve(), args.command
    if cmd in ('new', 'claim', 'release', 'checkpoint', 'verify', 'complete'):
        try:
            from storage import EditError
        except ModuleNotFoundError as exc:
            raise Invalid('Install ruamel.yaml for comment-preserving edits') from exc
        try:
            return write_task(args, root)
        except EditError as exc:
            raise Invalid(str(exc)) from exc
    if cmd == 'backlog' and not args.check:
        with writing(root):
            old = previous(root)
            items = validate(root)
            publish(root, items, old)
            return {'valid': True, 'count': len(items)}
    items = validate(root)
    if cmd in ('backlog', 'validate'):
        if cmd == 'backlog' and previous(root) != backlog(root, items):
            raise Invalid('BACKLOG.md is missing or stale')
        return {'valid': True, 'count': len(items)}
    tasks = {key: item[1] for key, item in items.items()}
    if hasattr(args, 'id') and args.id not in tasks:
        raise Invalid(f'Unknown task {args.id}')
    registry = Registry(root)
    all_trees = cmd != 'active' or args.all_worktrees
    if all_trees and cmd != 'critical-path':
        registry.scan(tasks, active=True)
    queue = Queue(tasks, registry, all_trees=all_trees,
                  versioned=load(root / 'index.yml')['tracker_format'] == VERSIONED)
    if cmd == 'active':
        return [{k: v for k, v in queue.active[key].items() if k != 'token'} for key in sorted(queue.active)]
    if cmd == 'critical-path':
        return queue.critical_path()
    if cmd == 'stats':
        return queue.summary()
    if cmd in ('ready', 'blocked', 'next'):
        rows = queue.pending(cmd != 'blocked')
        return (rows[0] if rows else None) if cmd == 'next' else rows
    result = queue.explain(args.id)
    if cmd == 'resume':
        result.update(task=tasks[args.id], file=str(items[args.id][0].relative_to(root)))
    return result


def display(args, result):
    if args.json:
        print(json.dumps(result, ensure_ascii=False, default=str))
    elif args.command in ('validate', 'backlog'):
        print(f"OK: {result['count']} tasks")
    elif args.command == 'critical-path':
        print(' → '.join(result) or 'No unfinished tasks')
    elif args.command in ('ready', 'next', 'blocked', 'active'):
        for row in result if isinstance(result, list) else ([result] if result else []):
            owner = row.get('assignee') or ('(owner unknown)' if args.command == 'active' else '')
            parts = [row['id'], row.get('priority'), row.get('title'), owner, row.get('worktree')]
            for key in ('blockers', 'unblocks', 'conflicts'):
                if row.get(key):
                    parts.append(f"{key}: {', '.join(row[key])}")
            print('  '.join(part for part in parts if part))
        if not result:
            print('No matching tasks')
    else:
        import yaml
        print(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), end='')


def main():
    args = options()
    try:
        display(args, run(args))
        return 0
    except (ValueError, OSError, EOFError) as exc:
        print(json.dumps({'error': str(exc)}, ensure_ascii=False) if args.json else str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

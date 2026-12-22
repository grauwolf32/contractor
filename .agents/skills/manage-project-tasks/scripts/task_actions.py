"""The single mutation path for opted-in projects. Caller holds writing(root)."""
from datetime import datetime, timezone
from pathlib import Path
import re

import storage
import versioned_tasks
from coordination import Conflict, Registry
from task_queue import Queue
from task_rules import (FORMATS, ID_PATTERN, MAX_FILES, MAX_TOTAL, VERSIONED, Invalid,
                        assignee, existing_commits, load, nonempty, parse, validate)
from task_views import previous, publish


def change_fields(old, fields, actor):
    """Enforce allowed transitions, including transitions without an existing ref."""
    updates = dict(fields)
    remove = []
    before = old['status']
    after = updates.get('status', before)
    if before != after:
        allowed = {
            'pending': ('in_progress', 'deferred', 'archived'),
            'in_progress': ('pending', 'completed', 'deferred', 'archived'),
            'deferred': ('pending', 'archived'),
            'archived': ('pending',),
            'completed': (),
        }
        if after not in allowed.get(before, ()):
            raise Invalid(f'Unsupported status transition {before} → {after}')
    if before == 'in_progress' or after == 'in_progress':
        if not nonempty(actor) or len(actor) > 160 or any(ord(c) < 32 for c in actor):
            raise Invalid('Specify the responsible agent')
        if assignee(old) and actor != assignee(old):
            raise Conflict(f"{old['id']}: belongs to {assignee(old)}")
        if after == 'pending':
            remove.extend(('assignee', 'owner'))
        else:
            remove.append('owner')
            updates['assignee'] = actor
    if 'progress' in updates:
        if before != 'in_progress' or after != before:
            raise Invalid('Only the current agent can checkpoint a task in progress')
        progress = updates['progress']
        if not isinstance(progress, dict) or set(progress) - {
                'completed', 'remaining', 'next_action', 'blockers', 'artifacts'}:
            raise Invalid('Invalid checkpoint fields')
        updates['progress'] = dict(progress, updated_at=datetime.now(timezone.utc).isoformat())
    if any(k in updates for k in ('completion', 'implementation_commit')) and (
            after != 'completed' or before == after):
        raise Invalid('Supply completion evidence only when completing a task')
    if before != after and after in ('deferred', 'archived'):
        disposition = updates.get('disposition')
        if not isinstance(disposition, dict) or disposition.get('previous_status') != before:
            raise Invalid('Disposition must record the previous status')
    elif 'disposition' in updates:
        raise Invalid('Disposition requires a transition to deferred or archived')
    return updates, remove


def mutate(root, records, tasks, *, item=None, expected=None, fields=None,
           actor=None, create=None, registry=None, recheck=None, dry_run=False):
    """Validate the rendered candidate together with its siblings before publication."""
    root = Path(root).resolve()
    registry = registry or Registry(root)
    native = load(root / 'index.yml').get('tracker_format') == VERSIONED
    if create is not None:
        key = create['id']
        pattern = versioned_tasks.TASK_ID if native else ID_PATTERN
        if not isinstance(key, str) or not re.fullmatch(pattern, key) or len(key) > 64 or create['status'] != 'pending':
            raise Invalid('Expected a new pending task with an uppercase ID')
        if not nonempty(create.get('goal')):
            raise Invalid('A nonempty task goal is required')
        if key in tasks:
            raise Conflict(f'{key}: ID already exists')
        old = None
        if native:
            create = dict(create, taskline=True)
        raw = storage.render_new_task(create)
        path = root / (versioned_tasks.filename(create) if native else key.lower() + '.yml')
    else:
        old = item['data']
        key = old['id']
        if native and old['status'] == 'in_progress' and not assignee(old):
            raise Conflict(f'{key}: confirm the existing owner and record assignee in YAML first')
        updates, remove = change_fields(old, fields, actor)
        if native and updates.get('status') == 'in_progress':
            updates['taskline'] = True
            progress = old.get('progress')
            if not old.get('taskline') and isinstance(progress, dict) and nonempty(progress.get('remaining')):
                updates['progress'] = {'remaining': [progress['remaining']]}
        raw, status = storage.render_edit(root, item, updates, expected, remove=remove)
        path = root / item['file']
        if status in ('completed', 'archived'):
            path = root / 'done' / path.name
        else:
            path = root / path.name
    projected = dict(records)
    if old:
        del projected[root / item['file']]
    if path in projected:
        raise Conflict(f'{path.name}: destination exists')
    projected[path] = raw
    candidate = validate(root, projected)
    new = candidate[key][1]
    # Releases may squash history. Check the real object at delivery and retain
    # the native full-hash requirement for recorded history.
    if native and new['status'] == 'completed' and old['status'] != 'completed':
        if not existing_commits(root, {new['implementation_commit']}):
            raise Invalid(f'{key}: implementation_commit is not an existing commit')
    if dry_run:
        return {'id': key, 'status': new['status'], 'verified_metadata': True}
    registry.scan(tasks, ids=not old, active=bool(old))
    conflicts = []
    if old and old['status'] != 'in_progress' and new['status'] == 'in_progress':
        conflicts = Queue(tasks, registry).conflicts(key, new.get('affected_paths', []))
    saved_view = previous(root)
    if recheck:
        recheck()
    with registry.transition(old, new):
        if old is None:
            filename = storage.create_task(root, key, raw, filename=path.name)
        else:
            filename = storage.publish_edit(root, item, (raw, status), expected)
    try:
        publish(root, candidate, saved_view)
    except (OSError, ValueError) as exc:
        raise storage.EditError(f'{key}: YAML saved. Recheck the file and regenerate BACKLOG.md. {exc}', 500) from exc
    return {'id': key, 'status': new['status'], 'file': filename, 'conflicts': conflicts}


def snapshot(root):
    """Capture a bounded input for projection. Refuse non-opted-in projects."""
    root = Path(root).resolve()
    policy = load(root / 'index.yml')
    if not isinstance(policy.get('tracker_format'), str) or policy['tracker_format'] not in FORMATS:
        raise Invalid('Expected tracker_format: file-tasks-v1 or versioned-tasks-v1')
    native = policy['tracker_format'] == VERSIONED
    pattern = versioned_tasks.TASK_ID if native else ID_PATTERN
    statuses = storage.STATUSES | {'partial'} if native else storage.STATUSES
    records = {}
    tasks = {}
    paths = {}
    total = 0
    for folder in (root, root / 'done'):
        if folder.is_symlink():
            raise Invalid('done/ must not be a symlink')
        for path in folder.glob('*'):
            if path.suffix not in ('.yml', '.yaml') or path.name in ('index.yml', 'epics.yml'):
                continue
            raw = storage.read_yaml_file(root, path)
            total += len(raw.encode())
            if total > MAX_TOTAL or len(records) >= MAX_FILES:
                raise Invalid('Tracker exceeds file or size limit')
            records[path] = raw
            data = parse(path, raw, versioned=native)
            key = data.get('id')
            if not isinstance(key, str) or not re.fullmatch(pattern, key) or key in tasks:
                raise Invalid(f'{path.name}: missing, duplicate or invalid ID')
            if not isinstance(data.get('status'), str) or data['status'] not in statuses:
                raise Invalid(f'{path.name}: invalid status')
            paths[key] = path
            tasks[key] = data
    return policy, records, tasks, paths

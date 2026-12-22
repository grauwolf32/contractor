"""Local Git coordination. A ref is a reservation, never a substitute for task YAML."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import uuid

from task_rules import ID_PATTERN, VERSIONED, Invalid, assignee, nonempty, parse, unchanged
from versioned_tasks import TASK_ID

WORKTREE_ID = re.compile(rf'^({ID_PATTERN}[A-Z]?)(?:-|$)')


class Conflict(Invalid):
    pass


@contextmanager
def writing(root):
    """Serialize cooperating writers in this directory, including non-Git trackers."""
    if os.name == 'posix':
        import fcntl
        fd = os.open(root, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)
    else:
        yield


def suggest(ids, prefix=None):
    families = Counter()
    numbers = {}
    for task_id in sorted(ids):
        if not re.fullmatch(ID_PATTERN, task_id) or len(task_id) > 64:
            continue
        key, digits = task_id.rsplit('-', 1)
        families[key] += 1
        high, width = numbers.get(key, (0, 3))
        numbers[key] = max(high, int(digits)), max(width, len(digits))
    prefix = prefix or (families.most_common(1)[0][0] if families else 'T')
    if not isinstance(prefix, str) or not re.fullmatch('[A-Z][A-Z0-9]*', prefix):
        raise Invalid('Invalid ID prefix')
    high, width = numbers.get(prefix, (0, 3))
    candidate = f'{prefix}-{high+1:0{width}d}'
    if len(candidate) > 64:
        raise Invalid('ID prefix or sequence too long')
    return candidate


def suggest_for(ids, policy, prefix=None):
    if policy.get('tracker_format') != VERSIONED:
        return suggest(ids, prefix or policy['project'].get('id_prefix'))
    # Numeric order matters at V9 → V10. A suffix such as 008A occupies slot 008.
    high = {}
    for key in ids:
        if len(key) <= 64 and TASK_ID.fullmatch(key):
            family, digits = key.split('-')
            high[family] = max(high.get(family, 0), int(digits[:3]))
    if prefix is None:
        latest = max((int(v[1:]) for v in high if v != 'MVP'), default=1)
        if high.get(f'V{latest}') == 999:
            latest += 1
        prefix = f'V{latest}'
    if len(prefix) > 60 or not re.fullmatch(r'MVP|V[0-9]+', prefix) or high.get(prefix) == 999:
        raise Invalid('Choose a version prefix with available IDs')
    return f'{prefix}-{high.get(prefix, 0)+1:03d}'


class Registry:
    """Compare-and-swap a small Git blob per ID. Shared by linked worktrees only."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.refs = {}
        self.trees = {}
        self.branches = {}
        self.assigned_roots = {}
        self.reserved = set()
        self.closed_elsewhere = set()
        self.external = {}
        self.scanned_ids = False
        self.repo = None
        if not any((p / '.git').exists() for p in (self.root, *self.root.parents)):
            return
        self.repo = Path(self.git('rev-parse', '--show-toplevel').strip()).resolve()
        relative = self.root.relative_to(self.repo)
        key = hashlib.sha256(os.fsencode(relative)).hexdigest()[:20]
        self.namespace = f'refs/taskline/{key}/'
        for line in self.git('for-each-ref', '--format=%(refname) %(objectname)', self.namespace).splitlines():
            ref, oid = line.split()
            task_id = ref.removeprefix(self.namespace)
            if re.fullmatch(ID_PATTERN, task_id) or TASK_ID.fullmatch(task_id):
                self.refs[task_id] = oid
        self.reserved.update(self.refs)
        for record in self.git('worktree', 'list', '--porcelain', '-z').split('\0\0'):
            path = record.split('\0')[0]
            if not path.startswith('worktree '):
                continue
            tree = Path(path[9:]).resolve() / relative
            if tree == self.root or not tree.is_dir() or tree.resolve() != tree:
                continue
            self.trees[tree] = next((field[5:] for field in record.split('\0') if field.startswith('HEAD ')), '')
            self.branches[tree] = next((field.removeprefix('branch refs/heads/') for field in record.split('\0')
                                        if field.startswith('branch refs/heads/')), '')

    def git(self, *args, data=None):
        proc = subprocess.run(['git', '-C', str(self.root), *args], input=data, text=True,
                              capture_output=True, errors='surrogateescape')
        if proc.returncode:
            raise Conflict(proc.stderr.strip() or 'Git operation failed')
        return proc.stdout

    def scan(self, local, *, ids=False, active=False):
        """Include uncommitted tasks made by older clients. Skip copied history."""
        if ids:
            if self.scanned_ids and not active:
                return
            self.scanned_ids = True
            self.reserved.update(local)
        done_here = {key for key, task in local.items() if task['status'] in ('completed', 'archived')}
        candidates = []
        for root, head in self.trees.items():
            for folder in (root, root / 'done'):
                if not folder.is_dir() or folder.is_symlink():
                    continue
                for path in folder.iterdir():
                    if path.suffix not in ('.yml', '.yaml'):
                        continue
                    match = WORKTREE_ID.match(path.stem.upper())
                    if not match:
                        continue
                    task_id = match[1]
                    self.reserved.add(task_id)
                    if not active or task_id in done_here or task_id in self.refs:
                        continue
                    if folder != root and task_id not in local:
                        continue
                    current = local.get(task_id, {})
                    if current.get('status') == 'in_progress' and self.branches[root] != assignee(current):
                        continue
                    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
                        raise Conflict(f'Cannot inspect task {path}')
                    raw = path.read_bytes()
                    if folder == root and b'in_progress' not in raw:
                        continue
                    candidates.append((root, head, path, task_id, raw.decode()))
        if candidates:
            self.scan_candidates(candidates, local)
        if active:
            for task_id, record in self.read_refs().items():
                if record['status'] == 'in_progress':
                    self.external[task_id] = record
                elif record['status'] in ('completed', 'archived', 'deferred'):
                    self.closed_elsewhere.add(task_id)
            for task_id in done_here:
                self.external.pop(task_id, None)

    def scan_candidates(self, candidates, local):
        # A detached or old merged checkout may still say "in_progress" long
        # after a task was released. Keep local changes, skip inherited blobs.
        ancestors = set(self.git('rev-list', 'HEAD').splitlines())
        # An orphaned release baseline has no shared commits with older releases.
        # Reserve their IDs but ignore their inherited states. Local edits and
        # explicit CAS reservations still count, even across a history reset.
        related = set(ancestors)
        tips = {head for _, head, *_ in candidates} - ancestors
        if tips:
            history = self.git('rev-list', '--parents', '--topo-order', '--reverse', '--stdin',
                               data=''.join(head + '\n' for head in tips))
            for line in history.splitlines():
                node, *parents = line.split()
                if any(parent in related for parent in parents):
                    related.add(node)
        relative = self.root.relative_to(self.repo)
        specs = []
        for root, head, path, _, _ in candidates:
            name = (relative / path.relative_to(root)).as_posix()
            if '\n' in name or '\r' in name:
                raise Conflict('Invalid worktree task filename')
            specs.append(f'{head}:{name}\n')
        rows = self.git('cat-file', '--batch-check=%(objectname)', data=''.join(specs)).splitlines()
        for (root, head, path, task_id, raw), oid in zip(candidates, rows, strict=True):
            current = local.get(task_id, {})
            if current.get('status') == 'in_progress':
                # A legacy assignee often names its branch. Prefer the actual
                # owner checkout over arbitrary inherited copies, even if merged.
                if path.parent == root and self.branches[root] == assignee(current):
                    observed = parse(path, raw)
                    if (observed.get('id') == task_id and observed.get('status') == 'in_progress'
                            and assignee(observed) == assignee(current)):
                        self.assigned_roots[task_id] = root
                continue
            if (head in ancestors or head not in related) and unchanged(raw, oid):
                continue
            if path.parent != root:
                self.closed_elsewhere.add(task_id)
                continue
            task = parse(path, raw)
            if task.get('status') == 'in_progress' and task.get('id') == task_id:
                paths = task.get('affected_paths', [])
                if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
                    raise Conflict(f'{task_id}: invalid affected_paths in {path}')
                self.external[task_id] = {
                    'id': task_id, 'assignee': assignee(task), 'worktree': str(root),
                    'status': 'in_progress', 'affected_paths': paths, 'source': 'yaml'}

    def read_refs(self):
        if not self.refs:
            return {}
        # Bound the target size before loading the JSON blobs.
        objects = ''.join(v + '\n' for v in self.refs.values())
        details = self.git('cat-file', '--batch-check', data=objects).splitlines()
        total = 0
        for line in details:
            fields = line.split()
            if len(fields) != 3 or fields[1] != 'blob' or int(fields[2]) > 1024 * 1024:
                raise Conflict('Unexpected Taskline ref target')
            total += int(fields[2])
        if total > 64 * 1024 * 1024:
            raise Conflict('Taskline reservation data exceeds 64 MiB')
        lines = iter(self.git('cat-file', '--batch', data=objects).splitlines())
        result = {}
        for task_id, oid in self.refs.items():
            header = next(lines, '').split()
            if len(header) != 3 or header[:2] != [oid, 'blob'] or int(header[2]) > 1024 * 1024:
                raise Conflict(f'{task_id}: unexpected Taskline reservation')
            record = json.loads(next(lines, ''))
            if (not isinstance(record, dict) or record.get('id') != task_id or
                    not nonempty(record.get('status')) or
                    (record['status'] == 'in_progress' and (
                        not isinstance(record.get('affected_paths'), list) or
                        not all(isinstance(p, str) for p in record['affected_paths']) or
                        not nonempty(record.get('assignee')) or not nonempty(record.get('worktree'))))):
                raise Conflict(f'{task_id}: invalid Taskline reservation')
            result[task_id] = record
        return result

    @contextmanager
    def transition(self, old, new):
        task_id = new['id']
        previous = self.refs.get(task_id)
        if old is None and task_id in self.reserved:
            raise Conflict(f'{task_id}: ID already reserved in another worktree')
        if old and old['status'] != 'in_progress' and old['status'] != new['status']:
            if (task_id in self.closed_elsewhere and old['status'] not in ('archived', 'deferred')) or task_id in self.external:
                raise Conflict(f'{task_id}: already claimed or closed in another worktree')
        if old and old['status'] == 'in_progress':
            claim = self.external.get(task_id)
            if previous:
                if not claim or claim.get('assignee') != assignee(old):
                    raise Conflict(f'{task_id}: reservation belongs to another agent or is closed')
                owner_root = Path(claim['worktree'])
                if owner_root != self.root and (owner_root in self.trees or owner_root.exists()
                                                or new['status'] != 'pending'):
                    raise Conflict(f'{task_id}: release the claim in its original worktree')
        if not self.repo or (old and old['status'] == new['status']):
            yield
            return
        ref = self.namespace + task_id
        body = dict(id=task_id, status=new['status'], token=uuid.uuid4().hex)
        if new['status'] == 'in_progress':
            body.update(worktree=str(self.root), assignee=assignee(new), affected_paths=new.get('affected_paths', []))
        oid = self.git('hash-object', '-w', '--stdin', data=json.dumps(body, ensure_ascii=True)).strip()
        try:
            self.git('update-ref', ref, oid, previous or '0' * len(oid))
        except Conflict as exc:
            raise Conflict(f'{task_id}: reservation conflict, reload before retrying ({exc})') from exc
        try:
            yield
        except Exception:
            # Publication routines raise only before confirmation. Never overwrite a
            # later transition, and never retry a write with an unknown outcome.
            if previous:
                self.git('update-ref', ref, previous, oid)
            else:
                self.git('update-ref', '-d', ref, oid)
            raise

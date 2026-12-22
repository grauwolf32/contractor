"""Deterministic views over an already validated task graph."""
from collections import Counter, defaultdict, deque
from fnmatch import fnmatchcase
import re

from task_rules import assignee, versioned_blockers


def overlaps(a, b):
    # Literal paths are exact. For two globs, shared fixed prefixes give a
    # conservative warning, never a reason to block a claim.
    if fnmatchcase(a, b) or fnmatchcase(b, a):
        return True
    if '/**/' in b and fnmatchcase(a, b.replace('/**/', '/')):
        return True
    if '/**/' in a and fnmatchcase(b, a.replace('/**/', '/')):
        return True
    left, right = (re.split(r'[*?[]', s, 1)[0] for s in (a, b))
    return left != a and right != b and (left.startswith(right) or right.startswith(left))


class Queue:
    def __init__(self, tasks, registry, *, all_trees=True, versioned=False):
        self.tasks = tasks
        self.registry = registry
        self.active = dict(registry.external) if all_trees else {}
        self.holds = {}
        self.children = defaultdict(list)
        self.missing = {}
        self.unblocks = defaultdict(list)
        for key, task in tasks.items():
            if task['status'] == 'in_progress':
                source = registry.assigned_roots.get(key, registry.root)
                self.active.setdefault(key, dict(id=key, assignee=assignee(task),
                                                 status='in_progress', worktree=str(source),
                                                 affected_paths=task.get('affected_paths', []), source='yaml'))
            deps = task['depends_on']
            for dep in deps:
                self.children[dep].append(key)
            self.missing[key] = [d for d in deps if tasks[d]['status'] != 'completed']
            if task['status'] == 'pending':
                holds = versioned_blockers(task) if versioned else []
                if key in registry.closed_elsewhere:
                    holds.append('closed_elsewhere')
                if key in self.active:
                    holds.append('claimed_elsewhere')
                self.holds[key] = holds
                if not holds and len(self.missing[key]) == 1:
                    self.unblocks[self.missing[key][0]].append(key)

    def conflicts(self, key, paths):
        return sorted(other for other, record in self.active.items() if key != other
                      and any(overlaps(a, b) for a in paths for b in record.get('affected_paths', [])))

    def explain(self, key):
        task = self.tasks[key]
        active = self.active.get(key, {})
        reasons = []
        if task['status'] != 'pending':
            reasons.append(task['status'])
        reasons.extend(self.holds.get(key, []))
        reasons.extend(f"{d} ({self.tasks[d]['status']})" for d in self.missing[key])
        return dict(id=key, title=task['title'], status=task['status'], priority=task['priority'],
                    milestone=task.get('milestone'), assignee=active.get('assignee', assignee(task)),
                    ready=not reasons, blockers=reasons, unblocks=sorted(self.unblocks[key]),
                    conflicts=self.conflicts(key, task.get('affected_paths', [])))

    def pending(self, ready=True):
        items = [self.explain(k) for k, task in self.tasks.items() if task['status'] == 'pending']
        return sorted((x for x in items if x['ready'] == ready),
                      key=lambda x: (x['priority'], bool(x['conflicts']), -len(x['unblocks']),
                                     not x['milestone'], x['id']))

    def critical_path(self):
        """Longest remaining chain by task count. No duration estimates assumed."""
        degree = {k: len(v) for k, v in self.missing.items() if self.tasks[k]['status'] != 'completed'}
        queue = deque(sorted(k for k in degree if not degree[k]))
        depth = dict.fromkeys(degree, 1)
        parent = {}
        while queue:
            node = queue.popleft()
            for child in sorted(self.children[node]):
                if child not in degree:
                    continue
                if depth[child] < depth[node] + 1:
                    depth[child] = depth[node] + 1
                    parent[child] = node
                degree[child] -= 1
                if degree[child] == 0:
                    queue.append(child)
        targets = [k for k in depth if self.tasks[k]['status'] in ('pending', 'in_progress')]
        if not targets:
            return []
        node = min(targets, key=lambda k: (-depth[k], self.tasks[k]['priority'], k))
        chain = [node]
        while node in parent:
            node = parent[node]
            chain.append(node)
        return list(reversed(chain))

    def summary(self):
        ready = self.pending()
        counts = Counter(t['status'] for t in self.tasks.values())
        return dict(statuses=dict(counts), ready=len(ready), blocked=counts['pending'] - len(ready),
                    next=ready[0]['id'] if ready else None, critical_path=self.critical_path())

import copy
from concurrent.futures import ThreadPoolExecutor
import json
from unittest.mock import patch
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml
import taskctl


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.repo = Path(self.temp.name)
        self.root = self.repo / 'tasks'
        assets = Path(__file__).resolve().parents[1] / 'assets/tracker'
        shutil.copytree(assets, self.root)
        (self.root / 'done').mkdir()
        self.policy = yaml.safe_load((self.root / 'index.yml').read_text())
        self.policy['project']['name'] = 'Example'
        self.policy['execution_policy']['require_implementation_commit'] = False
        self.write_policy()
        (self.root / 'epics.yml').write_text(yaml.safe_dump({'epics': [{'id': 'core', 'title': 'Core', 'scope': 'Core application'}]}))
        self.base = {'schema_version': '1.0', 'id': 'T-001', 'title': 'Keep changes observable',
                     'epic': 'core', 'kind': 'feature', 'priority': 'P2', 'status': 'pending',
                     'depends_on': [], 'goal': 'A concrete outcome', 'scope': {'in': ['Boundary behavior'], 'out': []},
                     'acceptance_criteria': [{'id': 'A1', 'text': 'The result is observable'}],
                     'tests': [{'command': 'python -m unittest', 'covers': ['A1']}]}

    def tearDown(self):
        self.temp.cleanup()

    def write_policy(self):
        (self.root / 'index.yml').write_text(yaml.safe_dump(self.policy))

    def write_task(self, task_id='T-001', **changes):
        data = copy.deepcopy(self.base)
        data.update(changes, id=task_id)
        directory = self.root / 'done' if data['status'] in ('completed', 'archived') else self.root
        path = directory / (task_id.lower() + '.yml')
        path.write_text(yaml.safe_dump(data))
        return path, data

    def completed(self, task_id='T-001', **changes):
        return self.write_task(task_id, status='completed', completion={
            'summary': 'Implemented the result', 'verified_at': '2026-10-25',
            'tests': [{'command': 'python -m unittest', 'result': 'passed', 'evidence': 'Four tests passed with no skips'}]}, **changes)

    def cli(self, *args, root=None):
        return subprocess.run([sys.executable, '-B', str(Path(taskctl.__file__)), *args,
                               '--tasks', str(root or self.root)], capture_output=True, text=True)

    def test_bootstrap_and_deterministic_backlog(self):
        self.write_task(title='Render <safe> | title')
        self.assertEqual(len(taskctl.validate(self.root)), 1)
        self.assertNotEqual(self.cli('backlog', '--check').returncode, 0)
        self.assertEqual(self.cli('backlog').returncode, 0)
        original = (self.root / 'BACKLOG.md').read_bytes()
        self.assertIn(b'&lt;safe&gt; \\| title', original)
        self.assertEqual(self.cli('backlog', '--check').returncode, 0)
        self.assertEqual(self.cli('backlog').returncode, 0)
        self.assertEqual((self.root / 'BACKLOG.md').read_bytes(), original)
        self.write_task(title='Changed')
        self.assertNotEqual(self.cli('backlog', '--check').returncode, 0)

    def test_existing_custom_tracker_and_manual_backlog_are_preserved(self):
        self.write_task()
        (self.root / 'BACKLOG.md').write_text('Human notes\n')
        self.assertNotEqual(self.cli('backlog').returncode, 0)
        self.assertEqual((self.root / 'BACKLOG.md').read_text(), 'Human notes\n')
        del self.policy['tracker_format']
        self.write_policy()
        with self.assertRaisesRegex(taskctl.Invalid, 'existing project tools'):
            taskctl.validate(self.root)

    def test_duplicate_keys_ids_and_wrong_location(self):
        path, _ = self.write_task()
        path.write_text(path.read_text() + 'title: Another title\n')
        with self.assertRaisesRegex(taskctl.Invalid, 'unique strings'):
            taskctl.validate(self.root)
        path, _ = self.write_task()
        shutil.copy(path, self.root / 't-001-duplicate.yml')
        with self.assertRaisesRegex(taskctl.Invalid, 'duplicate id'):
            taskctl.validate(self.root)
        (self.root / 't-001-duplicate.yml').unlink()
        path.rename(self.root / 'done' / path.name)
        with self.assertRaisesRegex(taskctl.Invalid, 'location'):
            taskctl.validate(self.root)

    def test_missing_and_cyclic_dependencies(self):
        self.write_task(depends_on=['T-002'])
        with self.assertRaisesRegex(taskctl.Invalid, 'unknown dependency'):
            taskctl.validate(self.root)
        self.write_task('T-002', depends_on=['T-001'])
        with self.assertRaisesRegex(taskctl.Invalid, 'cycle'):
            taskctl.validate(self.root)

    def test_only_completed_dependencies_make_in_progress_ready(self):
        self.write_task(status='in_progress', assignee='tester', depends_on=['T-002'])
        self.write_task('T-002')
        with self.assertRaisesRegex(taskctl.Invalid, 'not completed'):
            taskctl.validate(self.root)
        (self.root / 't-002.yml').unlink()
        self.write_task('T-002', status='archived', disposition={'reason': 'Dropped', 'date': '2026-10-25', 'previous_status': 'pending', 'reopen_when': 'Explicit new scope'})
        with self.assertRaisesRegex(taskctl.Invalid, 'not completed'):
            taskctl.validate(self.root)
        (self.root / 'done/t-002.yml').unlink()
        self.completed('T-002')
        self.assertEqual(len(taskctl.validate(self.root)), 2)

    def test_declared_acceptance_and_evidence_must_match(self):
        self.write_task(tests=[{'command': 'python -m unittest', 'covers': ['A2']}])
        with self.assertRaisesRegex(taskctl.Invalid, 'covers'):
            taskctl.validate(self.root)
        (self.root / 't-001.yml').unlink()
        path, data = self.completed()
        data['completion']['tests'][0]['result'] = 'skipped'
        path.write_text(yaml.safe_dump(data))
        with self.assertRaisesRegex(taskctl.Invalid, 'passed result'):
            taskctl.validate(self.root)

    def test_completion_commit_must_already_exist(self):
        self.policy['execution_policy']['require_implementation_commit'] = True
        self.write_policy()
        self.completed(implementation_commit='a' * 40)
        with self.assertRaisesRegex(taskctl.Invalid, 'existing commit'):
            taskctl.validate(self.root)
        subprocess.run(['git', 'init', '-q', str(self.repo)], check=True)
        (self.repo / 'implementation.txt').write_text('Delivered behavior\n')
        subprocess.run(['git', '-C', str(self.repo), 'add', 'implementation.txt'], check=True)
        subprocess.run(['git', '-C', str(self.repo), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', '-c', 'core.hooksPath=/dev/null', 'commit', '-q', '--no-gpg-sign', '-m', 'feat: implement behavior'], check=True)
        commit = subprocess.check_output(['git', '-C', str(self.repo), 'rev-parse', 'HEAD'], text=True).strip()
        self.completed(implementation_commit=commit)
        self.assertEqual(len(taskctl.validate(self.root)), 1)

    def test_milestone_and_provenance_references(self):
        self.write_task(milestone='first', introduced_by='T-099')
        with self.assertRaisesRegex(taskctl.Invalid, 'introduced_by'):
            taskctl.validate(self.root)
        self.write_task('T-099')
        self.policy['milestones'] = [{'id': 'first', 'epic': 'core', 'outcome': 'First release', 'exit_task': 'T-002'}]
        self.write_policy()
        with self.assertRaisesRegex(taskctl.Invalid, 'exit_task'):
            taskctl.validate(self.root)
        self.write_task('T-002', depends_on=['T-001'], milestone='first')
        self.assertEqual(len(taskctl.validate(self.root)), 3)

    def test_milestone_tasks_and_exit_share_owner_and_membership(self):
        (self.root / 'epics.yml').write_text(yaml.safe_dump({'epics': [
            {'id': 'core', 'title': 'Core', 'scope': 'Core application'},
            {'id': 'operations', 'title': 'Operations', 'scope': 'Delivery infrastructure'}]}))
        self.policy['milestones'] = [{'id': 'first', 'epic': 'core', 'outcome': 'First release', 'exit_task': 'T-002'}]
        self.write_policy()
        self.write_task(milestone='first', epic='operations')
        self.write_task('T-002', milestone='first')
        with self.assertRaisesRegex(taskctl.Invalid, 'task epic must match milestone epic'):
            taskctl.validate(self.root)
        self.write_task(milestone='first')
        self.write_task('T-002', milestone='first', epic='operations')
        with self.assertRaisesRegex(taskctl.Invalid, 'exit_task epic must match milestone epic'):
            taskctl.validate(self.root)
        self.write_task('T-002')
        with self.assertRaisesRegex(taskctl.Invalid, 'exit_task must belong'):
            taskctl.validate(self.root)
        self.write_task('T-002', milestone='first')
        self.assertEqual(len(taskctl.validate(self.root)), 2)

    def test_structural_type_mutations_report_validation_errors(self):
        fields = ('id', 'title', 'goal', 'status', 'kind', 'priority', 'epic',
                  'depends_on', 'scope', 'acceptance_criteria', 'tests',
                  'milestone', 'introduced_by')
        for field in fields:
            for malformed in (None, [], {}, [1], {'x': 2}, 123, True):
                with self.subTest(field=field, value=malformed):
                    data = copy.deepcopy(self.base)
                    data[field] = malformed
                    (self.root / 't-001.yml').write_text(yaml.safe_dump(data))
                    try:
                        taskctl.validate(self.root)
                    except taskctl.Invalid:
                        pass
        self.write_task()
        for field in ('project', 'execution_policy', 'milestones'):
            original = copy.deepcopy(self.policy)
            for malformed in (None, [], {}, [1], {'x': 2}, 123, True):
                with self.subTest(policy_field=field, value=malformed):
                    self.policy = {**original, field: malformed}
                    self.write_policy()
                    try:
                        taskctl.validate(self.root)
                    except taskctl.Invalid:
                        pass
            self.policy = original
            self.write_policy()
        (self.root / 'epics.yml').write_text('epics: [null, [], {id: []}]')
        with self.assertRaises(taskctl.Invalid):
            taskctl.validate(self.root)

    def test_symlinks_and_malformed_values_fail_cleanly(self):
        path, _ = self.write_task()
        (self.root / 't-002.yml').symlink_to(path)
        with self.assertRaisesRegex(taskctl.Invalid, 'regular YAML'):
            taskctl.validate(self.root)
        (self.root / 't-002.yml').unlink()
        self.write_task(status='deferred', disposition={'reason': 'Paused', 'date': '2026-10-25', 'previous_status': [], 'reopen_when': 'Review'})
        self.assertNotEqual(self.cli('validate').returncode, 0)
        self.assertNotIn('Traceback', self.cli('validate').stderr)

    def test_readiness_and_completion_are_checked_independently(self):
        self.write_task(status='in_progress')
        with self.assertRaisesRegex(taskctl.Invalid, 'assignee'):
            taskctl.validate(self.root)
        self.write_task(status='in_progress', owner='legacy')
        taskctl.validate(self.root)
        self.write_task(owner='legacy', assignee='someone-else')
        with self.assertRaisesRegex(taskctl.Invalid, 'conflicting'):
            taskctl.validate(self.root)
        self.write_task()
        self.completed('T-002', depends_on=['T-001'], milestone='first')
        self.policy['milestones'] = [dict(id='first', epic='core', outcome='Done', exit_task='T-002')]
        self.write_policy()
        with self.assertRaisesRegex(taskctl.Invalid, 'not completed'):
            taskctl.validate(self.root)
        (self.root / 't-001.yml').unlink()
        self.write_task(status='archived', disposition=dict(reason='Obsolete', date='2026-10-25',
                        previous_status='pending', reopen_when='Change of plan'))
        with self.assertRaisesRegex(taskctl.Invalid, 'not completed'):
            taskctl.validate(self.root)

    def test_check_types_and_defect_evidence(self):
        for command in ('make tasks-check spec-check', 'make tasks-backlog && make tasks-check',
                        'python3 scripts/taskctl.py validate --tasks tasks'):
            self.write_task(tests=[dict(command=command, covers=['A1'], type='behavioral')])
            with self.assertRaisesRegex(taskctl.Invalid, 'behavioral or manual'):
                taskctl.validate(self.root)
        gate = dict(command='make tasks-check', covers=['A1'], type='structural')
        self.write_task(tests=[gate, dict(command='Compare displayed totals to fixture',
                                         type='manual', covers=['A1'])])
        taskctl.validate(self.root)
        self.write_task(tests=[gate], acceptance_criteria=[dict(id='A1', text='Tracker parses', type='structural')])
        taskctl.validate(self.root)
        (self.root / 't-001.yml').unlink()
        path, task = self.completed(kind='defect')
        with self.assertRaisesRegex(taskctl.Invalid, 'regression'):
            taskctl.validate(self.root)
        task['completion']['regression'] = dict(before='Incorrect row total', after='Total matches fixture')
        path.write_text(yaml.safe_dump(task))
        taskctl.validate(self.root)

    def test_invalid_progress_and_paths_rejected(self):
        for values in [dict(affected_paths=['../outside']), dict(affected_paths=['/absolute']),
                       dict(affected_paths=[{}]), dict(progress={'next_action': ''}),
                       dict(progress={'blockers': 'x'}), dict(progress={'updated_at': 'yesterday'}),
                       dict(progress=[]), dict(tests=[dict(command='test', covers=['A1'], type='maybe')])]:
            self.write_task(**values)
            with self.assertRaises(taskctl.Invalid):
                taskctl.validate(self.root)

    def output(self, *args, root=None):
        result = subprocess.run([sys.executable, '-B', str(Path(taskctl.__file__)), *args,
                                 '--json', '--tasks', str(root or self.root)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, (args, result.stderr))
        return json.loads(result.stdout)

    def test_queue_explains_priority_unlocks_milestone_conflict_and_longest_chain(self):
        self.write_task('T-001', affected_paths=['code/**'])
        self.write_task('T-002', status='in_progress', assignee='a', affected_paths=['code/main.py'])
        self.write_task('T-003')
        self.write_task('T-004', depends_on=['T-003'])
        self.write_task('T-005', depends_on=['T-004'])
        self.write_task('T-006', priority='P0')
        self.write_task('T-007', milestone='first')
        self.write_task('T-008')
        self.policy['milestones'] = [dict(id='first', epic='core', outcome='Done', exit_task='T-007')]
        self.write_policy()
        self.assertEqual([x['id'] for x in self.output('ready')], ['T-006','T-003','T-007','T-008','T-001'])
        self.assertEqual(self.output('next')['id'], 'T-006')
        self.assertEqual(self.output('stats')['blocked'], 2)
        self.assertEqual(self.output('critical-path'), ['T-003', 'T-004', 'T-005'])
        self.assertEqual(self.output('explain','T-003')['unblocks'], ['T-004'])
        self.assertEqual(self.output('blocked')[0]['blockers'], ['T-003 (pending)'])
        self.assertEqual(self.output('claim','T-001','--agent','b')['conflicts'], ['T-002'])
        self.assertNotEqual(self.cli('claim','T-004','--agent','b').returncode, 0)

    def test_claim_checkpoint_resume_release_preserve_comments_and_actor(self):
        path, _ = self.write_task(progress={'offline': 'old record'})
        path.write_text('# Keep me\n' + path.read_text())
        self.output('claim', 'T-001', '--agent', 'dev')
        self.assertNotEqual(self.cli('release', 'T-001', '--agent', 'other').returncode, 0)
        self.output('checkpoint', 'T-001', '--agent', 'dev', '--next-action', 'Recheck UI',
                    '--completed', 'CLI works', '--blocker', 'Browser', '--artifact', 'logs/report.txt')
        self.output('checkpoint', 'T-001', '--agent', 'dev', '--remaining', 'UI', '--clear-blockers')
        resume = self.output('resume','T-001')['task']
        self.assertEqual(resume['progress']['offline'], 'old record')
        self.assertEqual(resume['progress']['next_action'], 'Recheck UI')
        self.assertEqual(resume['progress']['completed'], ['CLI works'])
        self.assertEqual(resume['progress']['blockers'], [])
        self.assertIn('updated_at', resume['progress'])
        self.assertIn('# Keep me', path.read_text())
        self.output('release', 'T-001', '--agent', 'dev')
        self.assertNotIn('assignee', yaml.safe_load(path.read_text()))
        self.assertEqual(self.output('backlog','--check')['count'], 1)

    def test_create_verify_and_complete_never_runs_embedded_commands(self):
        marker = self.repo / 'must-not-exist'
        command = f'touch {marker}'
        new = self.output('new','--epic','core','--title','First','--goal','Goal',
                          '--criterion','Observed result','--test',command)
        self.assertEqual(new['id'], 'T-001')
        self.output('claim','T-001','--agent','a')
        evidence = self.repo / 'evidence.yml'
        record = dict(summary='Checked', verified_at='2026-10-25',
                      tests=[dict(command=command, result='passed', evidence='Four checks passed')])
        evidence.write_text(yaml.safe_dump(record))
        args = ['T-001','--agent','a','--evidence',str(evidence)]
        self.output('verify',*args)
        self.assertTrue((self.root / 't-001.yml').exists())
        self.output('complete',*args)
        self.assertTrue((self.root / 'done/t-001.yml').exists())
        self.assertFalse(marker.exists())
        self.assertEqual(self.output('backlog','--check')['count'], 1)
        self.assertIsNone(self.output('next'))

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.repo), '-c', 'user.name=Test',
             '-c', 'user.email=test@example.invalid', '-c', 'core.hooksPath=/dev/null', *args], text=True).strip()

    def commit_files(self):
        self.git('add','tasks')
        self.git('commit','--no-gpg-sign','-qm','fixture')
        return self.git('rev-parse','HEAD')

    def make_worktree(self):
        self.git('init','-q')
        self.commit_files()
        self.git('worktree','add','-qb','parallel',str(self.repo/'parallel'))
        return self.repo / 'parallel/tasks'

    def test_simultaneous_create_and_claim_in_linked_worktrees(self):
        self.write_task()
        other = self.make_worktree()

        def compete(args):
            def run(root):
                return subprocess.run([sys.executable, '-B', str(Path(taskctl.__file__)), *args,
                                       '--tasks', str(root)], capture_output=True, text=True)
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(run, [self.root, other]))
            self.assertEqual(sorted(r.returncode for r in results), [0, 1], [r.stderr for r in results])
            self.assertNotIn('Traceback', ''.join(r.stderr for r in results))
            return (self.root, other) if results[0].returncode == 0 else (other, self.root)

        create = ['new','--epic','core','--title','First','--goal','Goal','--criterion','Done','--test','test']
        winner, loser = compete([*create, '--id', 'T-002'])
        self.assertFalse((loser / 't-002.yml').exists())
        self.assertEqual(self.output(*create,root=loser)['id'], 'T-003')
        winner, loser = compete(['claim','T-001','--agent','same'])
        self.assertEqual(self.output('active','--all-worktrees',root=loser)[0]['id'],'T-001')
        self.assertIn('claimed_elsewhere', self.output('explain','T-001',root=loser)['blockers'])
        self.output('release','T-001','--agent','same',root=winner)
        self.output('claim','T-001','--agent','other',root=loser)
        self.output('checkpoint','T-001','--agent','other','--next-action','More tests',root=loser)

    def test_merged_stale_copy_ignored_but_local_claim_and_uncommitted_id_seen(self):
        path, task = self.write_task(status='in_progress', assignee='old')
        other = self.make_worktree()
        self.write_task()
        self.commit_files()
        self.assertTrue(self.output('explain', 'T-001')['ready'])
        task.update(assignee='parallel')
        (other / path.name).write_text(yaml.safe_dump(task))
        (other / 't-035-draft.yml').write_text(yaml.safe_dump(dict(self.base, id='T-035')))
        self.assertFalse(self.output('explain','T-001')['ready'])
        self.assertEqual(self.output('new','--epic','core','--title','Next','--goal','Goal',
                                     '--criterion','Done','--test','test')['id'], 'T-036')

    def test_legacy_active_prefers_assignee_checkout_over_inherited_copies(self):
        self.write_task(status='in_progress', owner='parallel')
        other = self.make_worktree()
        self.git('worktree','add','-qb','copy',str(self.repo/'copy'))
        self.assertEqual(self.output('active','--all-worktrees')[0]['worktree'], str(other.resolve()))
        self.assertEqual(self.output('active')[0]['worktree'], str(self.root.resolve()))

    def test_failed_publication_rolls_back_only_its_reservation(self):
        import storage
        from coordination import Registry
        from task_actions import mutate, snapshot
        path, task = self.write_task()
        self.make_worktree()
        _, records, tasks, _ = snapshot(self.root)
        with patch('storage.os.replace', side_effect=OSError('disk error')):
            with self.assertRaises(storage.EditError):
                mutate(self.root, records, tasks, item=dict(file=path.name, data=task),
                       fields=dict(status='in_progress'), actor='dev',
                       expected=storage.task_version(records[path.resolve()]))
        self.assertEqual(Registry(self.root).refs, {})
        self.assertEqual(yaml.safe_load(path.read_text())['status'],'pending')

    def test_filled_template_carries_coverage_and_external_path_conflicts(self):
        self.write_task(affected_paths=['sdk/**'])
        other = self.make_worktree()
        self.output('claim','T-001','--agent','peer',root=other)
        template = self.repo / 'template.yml'
        template.write_text(yaml.safe_dump(dict(self.base, id='', affected_paths=['sdk/lib.py'],
                            tests=[*self.base['tests'], dict(type='structural',command='make tasks-check')])))
        self.assertEqual(self.output('new','--from-file',str(template))['id'],'T-002')
        self.assertEqual(self.output('claim','T-002','--agent','dev')['conflicts'],['T-001'])
        self.assertEqual(self.output('backlog','--check')['count'],2)
        self.assertFalse((other / 't-002.yml').exists())

    def test_git_batch_and_frozen_legacy_exception(self):
        self.git('init','-q')
        commit = self.commit_files()
        path, _ = self.completed(kind='defect', implementation_commit=commit)
        self.completed('T-002', implementation_commit=commit)
        self.policy['execution_policy'].update(require_implementation_commit=True, legacy_completed_at=self.commit_files())
        self.write_policy()
        with patch('task_rules.subprocess.run', wraps=subprocess.run) as execute:
            taskctl.validate(self.root)
            batches = [c for c in execute.call_args_list if 'cat-file' in c.args[0]]
            self.assertEqual(len(batches), 1)
            self.assertEqual(batches[0].kwargs['input'], commit + '\n')
        path.write_text(path.read_text()+'# changed\n')
        with self.assertRaisesRegex(taskctl.Invalid, 'regression'):
            taskctl.validate(self.root)

    def versioned(self):
        self.policy.update(tracker_format='versioned-tasks-v1', project=dict(name='Example'),
                           milestones=[dict(id='release', outcome='Verified')], execution_policy={
                               'require_implementation_commit': True,
                               'task_statuses': dict.fromkeys(['pending', 'in_progress', 'completed',
                                                               'partial', 'deferred', 'archived'], ''),
                               'priorities': dict.fromkeys(['P0', 'P1', 'P2', 'P3'], '')})
        self.write_policy()
        self.base.update(milestone='release', context={})
        for kind in ('feature', 'defect', 'chore'):
            (self.root / 'templates' / f'{kind}.yml').write_text(yaml.safe_dump(dict(self.base, kind=kind)))

    def versioned_task(self, key, **fields):
        path, data = self.write_task(key, **fields)
        target = path.with_name(path.stem + '-example.yml')
        path.rename(target)
        return target

    def test_long_scalars_do_not_add_trailing_whitespace(self):
        import storage

        text = 'Preserve every word of the original observation. ' * 5 + 'Done.'
        data = dict(self.base, goal=text)
        created = storage.render_new_task(data)
        path = self.root / 't-001.yml'
        path.write_text('# Keep this note\n' + created)
        item = {'file': path.name, 'data': data}
        edited, _ = storage.render_edit(self.root, item, {'title': text},
                                         storage.task_version(path.read_text()))
        for name, raw in [('new', created), ('edit', edited)]:
            with self.subTest(operation=name):
                self.assertEqual(yaml.safe_load(raw)['goal'], text)
                self.assertFalse(any(line.endswith((' ', '\t')) for line in raw.splitlines()), raw)
        self.assertIn('# Keep this note', edited)
        self.assertEqual(yaml.safe_load(edited)['title'], text)
        literal = 'First line with two spaces  \nSecond line\n'
        special, _ = storage.render_edit(self.root, item, {'goal': literal},
                                          storage.task_version(path.read_text()))
        self.assertEqual(yaml.safe_load(special)['goal'], literal)
        self.assertEqual(yaml.safe_load(storage.render_new_task(dict(data, goal=literal)))['goal'], literal)

    def test_versioned_native_history_holds_and_generated_backlog(self):
        self.versioned()
        self.versioned_task('MVP-001', status='completed', implementation_commit='a' * 40,
                            context={'examples': {404: 'missing', 0.1: 'threshold'}}, tests=[])
        self.versioned_task('V9-099', status='partial')
        self.versioned_task('V10-001A', depends_on=['V9-099'])
        busy = self.versioned_task('V10-002', status='in_progress')
        self.versioned_task('V10-003', context={'decision_needed': 'Confirm scope'})
        self.versioned_task('V10-004', tests=[dict(command='make tasks-check', covers=['A1'])])
        self.assertEqual(self.output('ready'), [])
        self.assertEqual(self.output('explain','V10-001A')['blockers'], ['V9-099 (partial)'])
        self.assertEqual(self.output('explain','V10-003')['blockers'], ['decision_needed'])
        self.assertIn('behavioral', self.output('explain','V10-004')['blockers'][0])
        before = busy.read_bytes()
        for args in [('claim','V10-003'), ('claim','V9-099'), ('claim','V10-001A'),
                     ('claim','V10-004'), ('release','V10-002')]:
            self.assertNotEqual(self.cli(*args, '--agent', 'stranger').returncode, 0)
        self.assertEqual(busy.read_bytes(), before)
        self.output('backlog')
        view = (self.root / 'BACKLOG.md').read_text()
        self.assertIn('1 partial', view)
        self.assertIn('[V10-001A](v10-001a-example.yml)', view)
        self.assertIn('V9-099', view)
        self.assertEqual(self.output('backlog', '--check')['count'], 6)
        (self.root / 'BACKLOG.md').write_text('Human notes')
        self.assertNotEqual(self.cli('backlog').returncode, 0)
        self.assertEqual((self.root / 'BACKLOG.md').read_text(), 'Human notes')

    def test_versioned_ids_claim_checkpoint_and_verified_delivery(self):
        self.versioned()
        self.versioned_task('V9-999', status='partial')
        original = self.versioned_task('V10-008A', progress={'remaining':'Review', 'report':'observations'})
        other = self.make_worktree()
        key = 'V10-008A'
        args = ['new', '--epic','core','--title','Check rows!','--goal','Goal',
                '--criterion','Observed','--test','test']
        for invalid in [[], ['--milestone','unknown'], ['--milestone','release','--id','T-002']]:
            self.assertNotEqual(self.cli(*args, *invalid).returncode, 0)
        created = self.output(*args, '--milestone','release', root=other)
        self.assertEqual(created['file'], 'v10-009-check-rows.yml')
        self.assertEqual(self.output(*args, '--milestone','release')['id'], 'V10-010')
        self.output('claim', key, '--agent','one')
        self.assertEqual(self.output('explain',key,root=other)['blockers'], ['claimed_elsewhere'])
        self.assertNotEqual(self.cli('claim', key, '--agent','two', root=other).returncode, 0)
        self.output('checkpoint',key,'--agent','one','--next-action','Verify')
        progress = self.output('resume',key)['task']['progress']
        self.assertEqual((progress['report'],progress['remaining'],progress['next_action']),
                         ('observations',['Review'],'Verify'))
        self.output('release',key,'--agent','one')
        self.output('claim',key,'--agent','two')
        evidence = self.repo / 'evidence.yml'
        evidence.write_text('summary: Missing checks\n')
        args = [key,'--agent','two','--evidence',str(evidence),'--commit']
        commit = self.git('rev-parse','HEAD')
        self.assertNotEqual(self.cli('complete',*args,commit).returncode,0)
        evidence.write_text(yaml.safe_dump(dict(summary='Verified',verified_at='2026-10-25',
            tests=[dict(command='python -m unittest',result='passed',evidence='One passed')])))
        self.assertNotEqual(self.cli('verify',*args,'a'*40).returncode,0)
        self.assertTrue(self.output('verify',*args,commit)['verified_metadata'])
        self.assertTrue(original.exists())
        self.output('complete',*args,commit)
        self.assertFalse(original.exists())
        self.assertEqual(yaml.safe_load((self.root/'done'/original.name).read_text())['implementation_commit'],commit)
        self.assertEqual(self.output('explain',key,root=other)['blockers'],['closed_elsewhere'])
        self.output('backlog','--check')

    def test_versioned_catalog_templates_exit_and_names(self):
        self.versioned()
        path = self.versioned_task('V2-001')
        self.policy['milestones'][0]['exit_task'] = 'V2-002'
        self.write_policy()
        with self.assertRaisesRegex(taskctl.Invalid, 'exit_task'):
            taskctl.validate(self.root)
        self.versioned_task('V2-002')
        template = self.root / 'templates/chore.yml'
        original = template.read_text()
        template.write_text('kind: feature\n')
        with self.assertRaisesRegex(taskctl.Invalid, 'template'):
            taskctl.validate(self.root)
        template.write_text(original)
        path.rename(self.root / 'v2-001.yml')
        with self.assertRaisesRegex(taskctl.Invalid, 'file name'):
            taskctl.validate(self.root)
        (self.root/'epics.yml').write_text('epics: [{id: core, title: Core, specs: [docs/absent.md]}]')
        with self.assertRaisesRegex(taskctl.Invalid, 'missing spec'):
            taskctl.validate(self.root)

    def test_disconnected_release_ignores_old_status_but_retains_local_edits(self):
        path, data = self.write_task(status='in_progress', assignee='past')
        other = self.make_worktree()
        self.write_task()
        self.git('add','tasks')
        fresh = self.git('commit-tree', self.git('write-tree'), '-m', 'new release')
        self.git('switch','--detach',fresh)
        self.assertTrue(self.output('explain','T-001')['ready'])
        (other / path.name).write_text(yaml.safe_dump(dict(data, assignee='current')))
        self.assertFalse(self.output('explain','T-001')['ready'])

    def test_deep_chain_does_not_use_recursive_dfs(self):
        for n in range(1100):
            self.write_task(f'T-{n:04}', depends_on=[f'T-{n-1:04}'] if n else [])
        self.assertEqual(len(taskctl.validate(self.root)), 1100)


if __name__ == '__main__':
    unittest.main()

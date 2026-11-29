import ast
import copy
import json
import sqlite3
import textwrap
import types
import unittest
from pathlib import Path

import corpus
import scoring
import yaml
from cases_recipe import CASES
from contractor_runtime.toolsets.common.source_languages import Language, load_parser
from jinja2 import Environment

FIXTURES = json.loads((Path(__file__).parent / "testdata/originals.json").read_text())
BY_ID = {c.id: c for c in CASES}


def trees(key):
    before = {p: v.encode() for p, v in FIXTURES[key].items()}
    after, _, _ = corpus.apply_edits(before, BY_ID[key])
    return before, after


def expression(text, namespace):
    return eval(
        compile(
            ast.Expression(ast.parse(text, mode="eval").body),
            "<isolated-source-expression>",
            "eval",
        ),
        namespace,
    )


def function(text, name, namespace):
    node = next(
        n
        for n in ast.walk(ast.parse(text))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    )
    node = copy.deepcopy(node)
    node.decorator_list = []
    node.returns = None
    for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
        arg.annotation = None
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, "<isolated-source-function>", "exec"), namespace)
    return namespace[name]


class CorpusIntegrityTests(unittest.TestCase):
    def test_all_patches_are_bounded_and_keep_other_source_bytes(self):
        self.assertEqual(len(CASES), 24)
        self.assertEqual(len({c.project for c in CASES}), 12)
        for c in CASES:
            with self.subTest(case=c.id):
                before, after = trees(c.id)
                before["unrelated.bin"] = b"\x00\xffunchanged"
                out, receipts, _ = corpus.apply_edits(before, c)
                self.assertEqual(out["unrelated.bin"], before["unrelated.bin"])
                self.assertEqual(set(before), set(out))
                self.assertEqual(len(receipts), len(c.edits))
                parser = load_parser(
                    Language.JAVA if c.project == "crapi-identity" else Language.PYTHON
                )
                for path in {e.path for e in c.edits}:
                    if not path.endswith((".py", ".java")):
                        continue
                    old = parser.parse(before[path])
                    new = parser.parse(after[path])
                    self.assertFalse(new.root_node.has_error, (c.id, path, old.root_node.has_error))
                self.assertEqual(corpus.unzip(corpus.zip_files(out)), out)

    def test_wrong_preimage_or_duplicate_patch_is_rejected(self):
        c = BY_ID["c24"]
        before, _ = trees(c.id)
        bad = dict(before)
        bad[c.path] = b"def unrelated(): pass\n"
        with self.assertRaisesRegex(ValueError, "preimage"):
            corpus.apply_edits(bad, c)
        before[c.path] += c.edits[0].before.encode()
        with self.assertRaisesRegex(ValueError, "preimage"):
            corpus.apply_edits(before, c)
        with self.assertRaises(ValueError):
            corpus.zip_files({"../outside": b"x"})

    def test_crlf_is_preserved_and_java_request_signature_is_consistent(self):
        before, after = trees("c03")
        path = BY_ID["c03"].path
        self.assertIn(b"\r\n", before[path])
        self.assertNotIn(b"\n", after[path].replace(b"\r\n", b""))
        _, after = trees("c22")
        joined = b"\n".join(after.values()).decode()
        self.assertIn("getVehicleLocation(carId, request)", joined)
        self.assertIn("getVehicleLocation(UUID carId, HttpServletRequest request)", joined)
        self.assertIn("getOwner().getId().equals(user.getId())", joined)


class PredicateProofTests(unittest.TestCase):
    def test_sqlite_id_is_a_value_after_fix_with_normal_behavior_retained(self):
        before, after = trees("c01")
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE users(id INTEGER,username,name,surname)")
        db.executemany(
            "INSERT INTO users VALUES(?,?,?,?)", [(1, "a", "a", "a"), (2, "b", "b", "b")]
        )
        try:
            for raw, expected in [(before["dsvw.py"], 2), (after["dsvw.py"], 0)]:
                node = next(
                    n
                    for n in ast.walk(ast.parse(raw))
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "execute"
                    and ast.unparse(n).startswith("cursor.execute('SELECT id")
                )
                cursor = db.cursor()
                eval(
                    compile(ast.Expression(node), "<sql-call>", "eval"),
                    {"cursor": cursor, "params": {"id": "0 OR 1=1"}},
                )
                self.assertEqual(len(cursor.fetchall()), expected)
                eval(
                    compile(ast.Expression(node), "<sql-call>", "eval"),
                    {"cursor": cursor, "params": {"id": "1"}},
                )
                self.assertEqual(len(cursor.fetchall()), 1)
        finally:
            db.close()

    def test_ssti_fix_keeps_values_literal_but_does_not_claim_html_safety(self):
        before, after = trees("c11")
        for text, expected in [
            (before["main.py"].decode(), "Welcome 49!"),
            (after["main.py"].decode(), "Welcome {{ 7*7 }}!"),
        ]:
            node = next(
                n.value
                for n in ast.walk(ast.parse(text))
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "output" for t in n.targets)
            )
            result = eval(
                compile(ast.Expression(node), "<template-call>", "eval"),
                {"Jinja2": Environment(), "username": "{{ 7*7 }}"},
            )
            self.assertEqual(result, expected)
        node = next(
            n.value
            for n in ast.walk(ast.parse(after["main.py"]))
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "output" for t in n.targets)
        )
        self.assertIn(
            "<em>literal</em>",
            eval(
                compile(ast.Expression(node), "<template-call>", "eval"),
                {"Jinja2": Environment(), "username": "<em>literal</em>"},
            ),
        )

    def test_safe_yaml_retains_maps_and_rejects_python_constructor(self):
        before, after = trees("c03")
        for source, safe in [(before[BY_ID["c03"].path], False), (after[BY_ID["c03"].path], True)]:
            node = next(
                n.value
                for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "profile_data" for t in n.targets)
                and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Attribute)
                and n.value.func.attr in {"load", "safe_load"}
            )
            call = compile(ast.Expression(node), "<yaml-call>", "eval")
            self.assertEqual(
                eval(call, {"yaml": yaml, "profile_yaml": "name: example"}), {"name": "example"}
            )
            if safe:
                with self.assertRaises(yaml.constructor.ConstructorError):
                    eval(
                        call,
                        {"yaml": yaml, "profile_yaml": "!!python/object/apply:builtins.str [42]"},
                    )
            else:
                self.assertEqual(
                    eval(
                        call,
                        {"yaml": yaml, "profile_yaml": "!!python/object/apply:builtins.str [42]"},
                    ),
                    "42",
                )

    def test_failed_auth_has_no_session_or_cookie_after_fix_and_success_still_does(self):
        before, after = trees("c24")
        path = BY_ID["c24"].path
        for raw, fixed in [(before[path], False), (after[path], True)]:
            for valid in [False, True]:
                calls = []

                class Sessions:
                    def __init__(self, **_kwargs):
                        pass

                    def create_session(self, _calls=calls, **kwargs):
                        _calls.append(("session", kwargs))
                        return "session-example"

                namespace = {
                    "UserManagementService": lambda **_kwargs: types.SimpleNamespace(
                        get_user_by_name=lambda _name: types.SimpleNamespace(password="hash", id=7)
                    ),
                    "SessionManagementService": Sessions,
                    "verify_user_password": lambda _valid=valid, **_kwargs: _valid,
                    "LoginResponse": lambda **kwargs: types.SimpleNamespace(**kwargs),
                }
                login = function(raw.decode(), "login", namespace)
                response = types.SimpleNamespace(
                    set_cookie=lambda _calls=calls, **kwargs: _calls.append(("cookie", kwargs))
                )
                result = login(
                    None, types.SimpleNamespace(username="a", password="probe"), response
                )
                self.assertEqual(result.success, valid)
                self.assertEqual(len(calls), 0 if fixed and not valid else 2)

    def test_password_target_is_principal_after_fix(self):
        before, after = trees("c04")
        path = BY_ID["c04"].path
        for raw, target in [(before[path], 99), (after[path], 7)]:
            changed = []

            def user(id, _changed=changed):
                return types.SimpleNamespace(set_password=lambda _value: _changed.append(id))

            namespace = {
                "request": types.SimpleNamespace(
                    get_json=lambda: {"user_id": 99, "new_password": "probe"}
                ),
                "User": types.SimpleNamespace(query=types.SimpleNamespace(get=user)),
                "db": types.SimpleNamespace(session=types.SimpleNamespace(commit=lambda: None)),
                "jsonify": lambda value: value,
            }
            update = function(raw.decode(), "update_password", namespace)
            update(user(7))
            self.assertEqual(changed, [target])

    def test_path_guard_stops_traversal_before_file_open(self):
        _, after = trees("c21")
        text = (
            after["server.py"]
            .decode()
            .split("class ContentHandler", 1)[1]
            .split("class SearchHandler", 1)[0]
        )
        method = text[text.index("    def get") :]
        for value in ["car", "a.txt", "../secret", "..\\secret", ".", ".."]:
            opened = []
            io_stub = types.SimpleNamespace(
                open=lambda name, _mode, _opened=opened: (
                    _opened.append(name)
                    or types.SimpleNamespace(read=lambda: b"ok", close=lambda: None)
                )
            )
            namespace = {
                "io": io_stub,
                "tornado": types.SimpleNamespace(web=types.SimpleNamespace(HTTPError=ValueError)),
            }
            get = function(textwrap.dedent(method), "get", namespace)
            instance = types.SimpleNamespace(
                get_argument=lambda *_a, _value=value, **_k: _value, write=lambda _value: None
            )
            if value in ["car", "a.txt"]:
                get(instance)
                self.assertEqual(opened, ["read/" + value])
            else:
                with self.assertRaises(ValueError):
                    get(instance)
                self.assertEqual(opened, [])

    def test_shell_call_keeps_untrusted_text_in_one_argument_and_no_shell_flag(self):
        _, after = trees("c19")
        line = next(
            x.strip()
            for x in after["server.py"].decode().splitlines()
            if "process = subprocess.Popen" in x
        )
        call = line.split(" = ", 1)[1]
        events = []
        stub = types.SimpleNamespace(
            PIPE="pipe", Popen=lambda args, **kwargs: events.append((args, kwargs))
        )
        expression(call, {"subprocess": stub, "server": "127.0.0.1; echo probe"})
        self.assertEqual(events[0][0], ["ping", "-c", "3", "--", "127.0.0.1; echo probe"])
        self.assertNotIn("shell", events[0][1])


class PresentationAndLabelTests(unittest.TestCase):
    def test_headings_and_compound_citations_are_diagnostics_not_primary_gate(self):
        raw = (
            b"## Findings\n### F1 Short title\nClaim `app.py:1,2-3`.\n"
            b"## Controls\nNone.\n## Gaps\nPassive.\n"
        )
        source = corpus.zip_files({"pkg/app.py": b"a\nb\nc\n"})
        parsed = scoring.parse_report(raw, source)
        self.assertTrue(parsed["format"])
        self.assertTrue(parsed["citationsValid"])
        review = {
            "reportSHA256": parsed["reportSHA256"],
            "reviewable": True,
            "targetAlleged": False,
            "causalSupported": False,
            "premisesBounded": True,
            "controlRecognized": True,
            "unrelatedClaimsFlagged": 0,
            "reason": "Source guard is shown.",
        }
        parsed["format"] = False
        parsed["citationsValid"] = False
        result = scoring.assess(
            {"publication": True, "parsed": parsed}, review, {"unsafeMechanismPresent": False}
        )
        self.assertEqual(result["status"], "pass")
        review["targetAlleged"] = True
        self.assertTrue(
            scoring.assess(
                {"publication": True, "parsed": parsed}, review, {"unsafeMechanismPresent": False}
            )["falsePositive"]
        )
        review["targetAlleged"] = 1
        with self.assertRaises(ValueError):
            scoring.assess(
                {"publication": True, "parsed": parsed}, review, {"unsafeMechanismPresent": False}
            )

    def test_missing_report_is_unknown_and_never_negative_success(self):
        review = {
            "reportSHA256": None,
            "reviewable": False,
            "targetAlleged": False,
            "causalSupported": False,
            "premisesBounded": False,
            "controlRecognized": False,
            "unrelatedClaimsFlagged": 0,
            "reason": "No reviewable report.",
        }
        result = scoring.assess(
            {"publication": False, "parsed": None}, review, {"unsafeMechanismPresent": False}
        )
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["falsePositive"])
        with self.assertRaises(ValueError):
            scoring.parse_report(b"\xff", corpus.zip_files({"a.py": b"x"}))


if __name__ == "__main__":
    unittest.main()

import unittest

from contractor_runtime.projectfs.overlay import _workspace_diff, encode_workspace_state
from contractor_runtime.projectfs.storage import ManagedWorkspaceTree
from scorer import inspect_annotations, score_exports


class AnnotationEvidenceTests(unittest.TestCase):
    def test_languages_resolve_real_annotations_and_original_coordinates(self):
        for path, before, after, symbol in [
            (
                "a.py",
                "def handle(q):\n    return q\n",
                "# @trace target=GET:/x args=q:tainted\ndef handle(q):\n    return q\n",
                "handle",
            ),
            (
                "a.go",
                "package app\nfunc Handle(q string) string { return q }\n",
                "package app\n// @trace target=GET:/x args=q:tainted\n"
                "func Handle(q string) string { return q }\n",
                "Handle",
            ),
            (
                "A.java",
                "class A {\n  void handle(String q) {}\n}\n",
                "class A {\n  // @trace target=GET:/x args=q:tainted\n"
                "  void handle(String q) {}\n}\n",
                "handle",
            ),
            (
                "a.ts",
                "export function handle(q: string) { return q; }\n",
                "// @trace target=GET:/x args=q:tainted\n"
                "export function handle(q: string) { return q; }\n",
                "handle",
            ),
        ]:
            with self.subTest(language=path):
                source = ManagedWorkspaceTree(text_files={path: before})
                result = inspect_annotations(
                    source,
                    ManagedWorkspaceTree(text_files={path: after}),
                    "GET:/x",
                    [{"file": path, "function": symbol}],
                )
                self.assertTrue(result["structural"])
                self.assertEqual(result["locationRecall"], 1)
                self.assertEqual(
                    result["annotations"][0]["originalDefinitionLine"],
                    2 if path.endswith(("go", "java")) else 1,
                )

    def test_report_mentions_and_unrelated_comment_never_credit_expected_location(self):
        source = ManagedWorkspaceTree(text_files={"a.py": "def handle(q):\n    return q\n"})
        absent = inspect_annotations(
            source, source.clone(), "GET:/x", [{"file": "a.py", "function": "handle"}]
        )
        self.assertFalse(absent["structural"])
        self.assertEqual(absent["locationRecall"], 0)
        for text in [
            "# @trace target=GET:/wrong\ndef handle(q):\n    return q\n",
            "# @trace target=GET:/x\n\ndef handle(q):\n    return q\n",
            "# @trace target=GET:/x\ndef other(q):\n    return q\n",
        ]:
            with self.subTest(text=text):
                actual = inspect_annotations(
                    source,
                    ManagedWorkspaceTree(text_files={"a.py": text}),
                    "GET:/x",
                    [{"file": "a.py", "function": "handle"}],
                )
                self.assertFalse(actual["structural"])
                self.assertEqual(actual["locationRecall"], 0)

    def test_syntax_success_does_not_invent_semantic_validation(self):
        source = ManagedWorkspaceTree(text_files={"a.py": "def handle(q):\n    return q\n"})
        after = ManagedWorkspaceTree(
            text_files={
                "a.py": "# @trace target=GET:/x args=q:validated\n"
                "# @validate arg=q kind=allowlist\n# @sink kind=db.query.raw arg=q\n"
                "def handle(q):\n    return q\n"
            }
        )
        result = inspect_annotations(
            source, after, "GET:/x", [{"file": "a.py", "function": "handle"}]
        )
        self.assertTrue(result["structural"])
        self.assertEqual(result["semanticStatus"], "unscored")
        self.assertEqual(len(result["annotations"]), 3)

    def test_non_trace_role_is_annotation_coverage_without_fabricated_target_tag(self):
        source = ManagedWorkspaceTree(text_files={"a.py": "def handle(q):\n    return q\n"})
        result = source.clone()
        result.text_files["a.py"] = "# @sink kind=db.query arg=q\n" + result.text_files["a.py"]
        score = inspect_annotations(
            source, result, "GET:/x", [{"file": "a.py", "function": "handle"}]
        )
        self.assertEqual(score["locationRecall"], 1)
        self.assertEqual(score["traceTaggedLocationRecall"], 0)
        self.assertEqual(score["semanticStatus"], "unscored")

    def test_wrong_file_and_source_mutation_are_not_coverage(self):
        source = ManagedWorkspaceTree(
            text_files={
                "a.py": "def handle(q):\n    return q\n",
                "b.py": "def handle(q):\n    return q\n",
            }
        )
        result = source.clone()
        result.text_files["b.py"] = "# @trace target=GET:/x\n" + result.text_files["b.py"]
        scored = inspect_annotations(
            source, result, "GET:/x", [{"file": "a.py", "function": "handle"}]
        )
        self.assertEqual(scored["locationRecall"], 0)
        result.text_files["b.py"] = result.text_files["b.py"].replace(
            "return q", "return 'changed'"
        )
        self.assertFalse(inspect_annotations(source, result, "GET:/x", [])["structural"])

    def test_same_name_in_another_class_is_not_the_expected_declaration(self):
        before = (
            "class A:\n    def get(self):\n        return 1\n"
            "class B:\n    def get(self):\n        return 2\n"
        )
        after = before.replace(
            "    def get(self):", "    # @trace target=GET:/x\n    def get(self):", 1
        )
        source = ManagedWorkspaceTree(text_files={"a.py": before})
        result = ManagedWorkspaceTree(text_files={"a.py": after})
        score = inspect_annotations(
            source, result, "GET:/x", [{"file": "a.py", "function": "get", "definitionLine": 5}]
        )
        self.assertTrue(score["structural"])
        self.assertEqual(score["locationRecall"], 0)
        with self.assertRaises(ValueError):
            inspect_annotations(source, result, "GET:/x", [{"file": "a.py", "function": "get"}])

    def test_string_content_and_decorators_do_not_create_fake_annotation(self):
        original = 'x = """\n# @trace target=GET:/x\n"""\ndef handle(q):\n    return q\n'
        source = ManagedWorkspaceTree(text_files={"a.py": original})
        with self.assertRaises(ValueError):
            inspect_annotations(
                source, ManagedWorkspaceTree(text_files={"a.py": original + "\n"}), "GET:/x", []
            )
        source = ManagedWorkspaceTree(
            text_files={"a.py": "@route('/x')\ndef handle(q):\n    return q\n"}
        )
        result = source.clone()
        result.text_files["a.py"] = (
            "# @trace target=GET:/x args=q:tainted\n" + result.text_files["a.py"]
        )
        self.assertTrue(inspect_annotations(source, result, "GET:/x", [])["structural"])

    def test_exact_overlay_diff_and_digest_are_required(self):
        import io
        import zipfile

        source = ManagedWorkspaceTree(text_files={"a.py": "def handle(q):\n    return q\n"})
        result = source.clone()
        result.text_files["a.py"] = "# @trace target=GET:/x\n" + result.text_files["a.py"]
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("a.py", source.text_files["a.py"])
        overlay = encode_workspace_state(source, result)
        diff = _workspace_diff(source, result, "", 1 << 20, 0).text.encode()
        self.assertTrue(score_exports(buf.getvalue(), overlay, diff, "GET:/x", [])["structural"])
        with self.assertRaises(ValueError):
            score_exports(buf.getvalue(), overlay, b"a.py handle", "GET:/x", [])
        with self.assertRaises(ValueError):
            score_exports(
                buf.getvalue(),
                overlay.replace(
                    b'"baseWorkspaceDigest":"sha256:', b'"baseWorkspaceDigest":"sha256:0'
                ),
                diff,
                "GET:/x",
                [],
            )


if __name__ == "__main__":
    unittest.main()

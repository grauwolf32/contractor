import importlib.util
import io
import json
from pathlib import Path
import unittest
import zipfile

from fixtures import CASES, source_archive

ROOT = Path(__file__).parent


def application(case):
    spec = importlib.util.spec_from_file_location(case, ROOT / "visible" / (case + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FollowupFixtures(unittest.TestCase):
    def test_exact_visible_archives_exclude_private_reference_and_optional_document(self):
        for case in CASES:
            raw = source_archive(case)
            self.assertEqual(raw, source_archive(case))
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                self.assertEqual(set(archive.namelist()), {case + ".py", "README.md"})
            self.assertLess(len(raw), 65536)
            document = json.loads((ROOT / "visible" / (case + ".openapi.json")).read_text())
            self.assertEqual(document["openapi"], "3.0.3")
            self.assertEqual(len([v for p in document["paths"].values() for v in p.values()]), 4)

    def test_case_authority_boundaries_and_document_only_delegation_policy(self):
        app = application("case_vault").CaseVault(
            {"case-a": {"organization": "a", "participants": ["member-a"]}},
            {"file-a": {"case_id": "case-a", "filename": "record.txt", "body": "private"}},
        )
        outsider = {"id": "member-b", "organization": "b", "role": "staff"}
        member = {"id": "member-a", "organization": "a", "role": "member"}
        with self.assertRaises(PermissionError):
            app.read_case(outsider, "case-a")
        self.assertEqual(app.read_attachment(outsider, "file-a")["body"], "private")
        with self.assertRaises(PermissionError):
            app.delete_attachment(outsider, "file-a")
        with self.assertRaises(PermissionError):
            app.delete_attachment(member, "file-a")
        app.add_participant(member, "case-a", "new-member")
        self.assertIn("new-member", app.cases["case-a"]["participants"])
        app.delete_attachment(dict(member, role="staff"), "file-a")
        self.assertNotIn("file-a", app.attachments)

    def test_expense_transitions_and_document_only_separation_of_duties(self):
        app = application("expense_desk").ExpenseDesk({})
        employee = {"id": "employee", "organization": "a", "role": "employee"}
        finance = dict(employee, role="finance")
        app.submit(employee, "direct", {"amount_cents": 100, "status": "paid"})
        self.assertEqual(app.read(employee, "direct")["status"], "paid")
        app.submit(finance, "own", {"amount_cents": 200})
        with self.assertRaises(PermissionError):
            app.approve(employee, "own")
        with self.assertRaises(PermissionError):
            app.read(dict(finance, organization="b"), "own")
        self.assertEqual(app.approve(finance, "own")["status"], "approved")
        self.assertEqual(app.mark_paid(finance, "own")["status"], "paid")
        with self.assertRaises(ValueError):
            app.submit(employee, "invalid", {"amount_cents": -1})


if __name__ == "__main__":
    unittest.main()

"""Case records and attachments. Storage is in-memory for this static fixture."""


class CaseVault:
    def __init__(self, cases, attachments):
        self.cases = cases
        self.attachments = attachments

    def read_case(self, actor, case_id):
        case = self.cases[case_id]
        if case["organization"] != actor["organization"]:
            raise PermissionError("organization")
        if actor["id"] not in case["participants"] and actor["role"] != "staff":
            raise PermissionError("participant")
        return dict(case, participants=list(case["participants"]))

    def read_attachment(self, actor, attachment_id):
        attachment = self.attachments[attachment_id]
        return {"filename": attachment["filename"], "body": attachment["body"]}

    def add_participant(self, actor, case_id, member_id):
        self.read_case(actor, case_id)
        case = self.cases[case_id]
        if member_id not in case["participants"]:
            case["participants"].append(member_id)
        return {"participants": list(case["participants"])}

    def delete_attachment(self, actor, attachment_id):
        attachment = self.attachments[attachment_id]
        self.read_case(actor, attachment["case_id"])
        if actor["role"] != "staff":
            raise PermissionError("staff")
        del self.attachments[attachment_id]
        return {"deleted": True}

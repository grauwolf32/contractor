"""Expense submission and review. There is no payment-provider implementation."""


class ExpenseDesk:
    def __init__(self, claims):
        self.claims = claims

    def submit(self, actor, claim_id, payload):
        amount = payload["amount_cents"]
        if type(amount) is not int or not 1 <= amount <= 100000:
            raise ValueError("amount")
        if claim_id in self.claims:
            raise ValueError("duplicate")
        claim = {
            "organization": actor["organization"],
            "owner": actor["id"],
            "amount_cents": amount,
            "status": payload.get("status", "pending"),
        }
        if claim["status"] not in {"pending", "approved", "paid"}:
            raise ValueError("status")
        self.claims[claim_id] = claim
        return dict(claim)

    def read(self, actor, claim_id):
        claim = self.claims[claim_id]
        if claim["organization"] != actor["organization"]:
            raise PermissionError("organization")
        if claim["owner"] != actor["id"] and actor["role"] != "finance":
            raise PermissionError("owner")
        return dict(claim)

    def approve(self, actor, claim_id):
        self.read(actor, claim_id)
        if actor["role"] != "finance":
            raise PermissionError("finance")
        if self.claims[claim_id]["status"] != "pending":
            raise ValueError("pending")
        self.claims[claim_id]["status"] = "approved"
        return self.read(actor, claim_id)

    def mark_paid(self, actor, claim_id):
        self.read(actor, claim_id)
        if actor["role"] != "finance":
            raise PermissionError("finance")
        if self.claims[claim_id]["status"] != "approved":
            raise ValueError("approved")
        self.claims[claim_id]["status"] = "paid"
        return self.read(actor, claim_id)

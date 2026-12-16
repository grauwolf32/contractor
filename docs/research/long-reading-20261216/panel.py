"""Scorer-side only. Each partner changes exactly one scoped record."""

import json
from fractions import Fraction
from itertools import permutations

from design import HERE, source
from documents import make

# Goal, common records, two versions of the pivot, and correct short answers.
CASES = [
    (
        "Which club gets the twelfth workshop place? Give only the club name.",
        [
            "The workshop board uses sequential allocation. Begin with zero places per club. At each step assign one place to the highest quotient, votes divided by twice the number of places that club already holds plus one. Recompute after each award.",
            "Four eligible clubs and no others. West filed 170 votes. East filed 137. South filed 81. Thorn filed 72. These figures are before the signed adjustments and the supplemental packet.",
            "Audit of workshop eligibility. Remove 11 duplicate West votes and five duplicates from East. No deductions from South or Thorn. The afternoon newspaper repeated the unadjusted numbers.",
            "Packet rule. A supplemental envelope received strictly before the desk closed counts in full in addition to the filed totals. An envelope at or after closing counts for the next season only.",
            "The sole supplemental envelope is the green one. It holds 20 validated votes for South. A ledger photograph of the green votes is a copy, not a second batch.",
            "@",
            "Minutes on the workshop places. The actual closing bell rang at 16:00 local time. At exactly 16:00 the desk was already closed. An invitation mistakenly printed 16:15.",
            "The first twelve workshop places are allocated under the quotient rule, with no guaranteed places or ties broken in advance. A proposed switch to a lottery was rejected.",
        ],
        (
            "The green envelope was stamped at 16:00 local time. Its earlier postmark was 15:43. Only the desk stamp records receipt.",
            "The green envelope was stamped at 15:59 local time. Its earlier postmark was 15:43. Only the desk stamp records receipt.",
        ),
        ("East", "South"),
    ),
    (
        "Who receives the original drawing under the exchange agreement? Give only the recipient's name.",
        [
            "The drawing will be entrusted to the winner of the winter session named by the exchange agreement. A publicity copy naming Cara was drawn up from the first announcement.",
            "The exchange agreement points to the final entry on the blue card for the session actually printed in the winter edition. Manuscript and proof do not count.",
            "The actual print was made from block V. The first impression from block U was only for testing. A later impression from W belongs to the spring edition.",
            "The printer's register for V says to use the second session if the two-letter mark was AL, and the third if it was LA. No other marks were in use for this block.",
            "@",
            "Signed blue card. First session winner Cara, second session winner Theo, third session winner Eve. Supersede entries only by a signed change.",
            "Signed change to blue card. Session two now goes to Mara instead of Theo. A second slip purporting to replace Eve with Theo was never signed.",
            "The sketch in the brochure showing AL was made from the proof for block U. It does not record the mark on V. Block W carries LA.",
        ],
        (
            "An impression taken directly from block V shows its mark as AL. The printer certified the image.",
            "The sole impression taken directly from V has lost the letters. The block is gone. Nothing else records its mark.",
        ),
        ("Mara", None),
    ),
    (
        "Which mural won the binding vote? Give only its one-word name.",
        [
            "The four mural designs are Kestrel (K), Alder (A), Lake (L), and Dawn (D). Letters in a string go from best to worst. Each ballot counts for its first remaining design.",
            "Remove the sole lowest design, transfer each of its ballots to the highest surviving preference, and discard exhausted ballots. Repeat until a design has strictly over half of continuing ballots. No withdrawals or other criteria.",
            "Returned packet J. The tally for KALD was 21 and for DLKA was 16. The lobby display copied J and called Kestrel the winner before the other packets came in.",
            "Returned packet Q. The tally for ALDK was 13, for LKAD was 11 and for DK was four. Apply the separate signed correction to the Q tally.",
            "Signed correction to Q. Keep the listed ballots, and count the omitted envelope containing four ADL ballots and three DA ballots once. All of these ballots are genuine.",
            "The only eligible packets were J, Q and supplement T. The children made a replica of T using eight cards. Its marks are not votes.",
            "@",
            "A carbon copy circulated by the Lake club reports five LA ballots in T. The sealed amended return for T controls in all cases. Neither J nor Q includes T.",
        ],
        (
            "Sealed amended return T. There are five LA ballots in this packet and no others.",
            "Sealed amended return T. There are seven LA ballots in this packet and no others.",
        ),
        ("Dawn", "Lake"),
    ),
    (
        "Which performer is first in the parade? Give only the performer's name.",
        [
            "Parade roster in alphabetical order only. Alba, Ben, Cleo, Drew, Esme, Finn. Exactly six positions in a line, each performer once. Only the binding parade cards impose order.",
            "Binding parade card. Ben walks exactly two positions after Alba, with one person in between. The old note about walking immediately behind her refers to the curtain call.",
            "Binding parade card. Cleo is somewhere before Drew and Esme walks immediately next to Cleo, on either side.",
            "Binding parade card. Finn occupies one of the two ends of the line, and Drew does not occupy fifth position.",
            "@",
            "Binding parade card. Alba does not open the parade. The rehearsal list put Cleo first. Rehearsal has no authority over the parade order.",
            "The photographer requested that Esme walk in front of Cleo. A second request was copied from the first. Neither request constitutes a binding parade card.",
        ],
        (
            "Binding parade card. Esme walks behind Cleo. This card was signed for the parade.",
            "A proposal for Esme to walk behind Cleo is on file, marked request only. No binding parade card was issued for that proposal.",
        ),
        ("Cleo", None),
    ),
    (
        "At what earliest clock time may the doors open? Give only the time as HH:MM.",
        [
            "Doors may first open at or after the inspection ends, on a clock boundary of :00, :20 or :40. The provisional invitation said 11:00 before the pause was announced.",
            "Printing takes 35 minutes. Labelling starts when printing ends and takes 44 minutes of active work. Only labelling pauses from 10:00 until 10:17, then continues with its remaining work.",
            "@",
            "Lighting is independent. It begins at 09:05 and takes 50 minutes. Mounting begins immediately when both lighting and labelling are finished.",
            "Mounting is uninterrupted and takes 28 minutes under the latest signed order. A previous version stated 18. The two posted forms are reproductions of that earlier version.",
            "On a separate track the tour starts at 09:40 and runs for 74 minutes. Inspection waits for both mounting and the tour to finish and then starts immediately.",
            "The signed digital supplement sets inspection duration at nine minutes, replacing 15 on the printed sheet. All clocks refer to local time and there are no other opening conditions.",
        ],
        (
            "The final print record fixes the start of printing at 09:00. Ignore the proposed start of 09:10.",
            "The final print record fixes the start of printing at 09:13. Ignore the proposed start of 09:10.",
        ),
        ("11:20", "11:40"),
    ),
    (
        "Which studio gets the conservation voucher? Give only the studio name.",
        [
            "Voucher allocation is determined by the total eligible pages. At least 200 sends it to Jade. Otherwise it goes to Coral. Count the two folios and the one approved appendix only.",
            "Gold folio. There are 88 numbered leaves. Count one page per leaf, except that a signed erratum removes every leaf with a number divisible by 11, starting at 11.",
            "Silver folio. There are 62 numbered leaves and both sides of each count as pages before deductions. The visitor guide incorrectly counted just one side.",
            "Signed deduction to Silver. Exclude both sides of each of the last six leaves. The same six were blacked out in a later photo. Apply the deduction only once.",
            "@",
            "Appendix ledger. In edition P the approved appendix adds seven pages. In edition Q it adds eight. No other edition exists. Only the edition used in the sealed binding counts.",
            "The two reviews crediting Coral quote the same draft calculation based on edition P. That draft concerned the proofs, and no reviewer attended the binding.",
        ],
        (
            "The binder's sealed tag specifies edition Q. The exhibit label showing P belongs to the proof.",
            "The binder's tag is illegible. The sealed binding is unavailable and no other record distinguishes P from Q.",
        ),
        ("Jade", None),
    ),
    (
        "Which room hosts the string trio after all effective orders? Give only the room name.",
        [
            "Starting assignment. The string trio is in Cedar. Other rooms in the concert exchange are Dune, Echo, Flint and Grove. Apply each effective order to the current assignment.",
            "The concert office processes orders by ascending number. At a given number, the highest signed revision replaces the entire previous order. Unsigned drafts are ignored. A cancelled order has no effect.",
            "Concert order 40, signed revision 1. Swap the contents of Flint and Dune. Concert order 10, signed revision 1. Swap Cedar with Echo.",
            "Concert order 20, signed revision 1. Move each group in Echo to Cedar, Cedar to Flint and Flint to Echo simultaneously. The lobby sheet relies on this revision.",
            "Concert order 30, signed revision 1. Swap Grove with Flint. A proposed cancellation of 30 is unsigned.",
            "Concert order 20, signed revision 2. Instead rotate Echo to Grove, Grove to Dune and Dune to Echo simultaneously. Leave other rooms as they are.",
            "@",
            "Concert order 50, signed revision 1. Rotate Dune to Cedar, Cedar to Flint, Flint to Dune simultaneously. A second copy entered in the mailing book is the same order.",
        ],
        (
            "Concert order 40 revision 2. Cancel order 40. The change is unsigned, marked draft.",
            "Concert order 40 revision 2. Cancel order 40. The change is signed and effective.",
        ),
        ("Cedar", "Dune"),
    ),
    (
        "Which book gets the display stand? Give only the book title.",
        [
            "Display prize. A book needs three distinct valid judges. Retain the latest signed correction per judge per book. Newspaper extracts count as copies. Consider only Iris, Plum and Stone.",
            "For each eligible book take the median, averaging the middle two if needed. Higher wins. Break equal medians by the higher lowest valid score. Break a remaining tie in favour of the narrower book.",
            "Iris is 38 mm wide. Judge A gave 97, B gave 94, C gave 86, D gave 84. The publicity office recommended Iris on the first tally.",
            "Plum is 45 mm wide. Judge A gave 91, B gave 88 and C gave 87. The newspaper's extract of A was printed twice. It is not a new judge.",
            "Stone is 36 mm wide. Judge C gave 97 and judge D gave 95. Two press clippings of D's review are the only other numbers entered for Stone.",
            "Signed corrections for Iris in time order. First B changes to 96. Later B changes to 90. The proposed change of C to 89 never received a signature.",
            "@",
            "The sole signed correction on the damaged slip is for Plum judge B. The two possible readings are 88 and 86. Its first newspaper transcription reads 86 from a working copy. Only a certified reading of the final slip would settle it.",
        ],
        (
            "The conservator certified the reading of the damaged final slip as 86. No other correction follows.",
            "The final slip disintegrated before certification. Its surviving impressions are consistent with both readings and there is no further copy.",
        ),
        ("Iris", None),
    ),
]


def validate(ok, why):
    if not ok:
        raise ValueError(why)


def election(n):
    active = set("KALD")
    while len(active) > 1:
        points = {x: 0 for x in active}
        for pref, amount in [
            ("KALD", 21),
            ("DLKA", 16),
            ("ALDK", 13),
            ("LKAD", 11),
            ("DK", 4),
            ("ADL", 4),
            ("DA", 3),
            ("LA", n),
        ]:
            label = next((x for x in pref if x in active), None)
            if label:
                points[label] += amount
        if max(points.values()) * 2 > sum(points.values()):
            return max(points, key=points.get)
        validate(list(points.values()).count(min(points.values())) == 1, "tie")
        active.remove(min(points, key=points.get))
    return active.pop()


def oracle():
    def place(packet):
        return sorted(
            (
                (Fraction(votes, 2 * i + 1), name)
                for votes, name in zip(
                    [159, 132, 81 + packet, 72],
                    ["West", "East", "South", "Thorn"],
                    strict=True,
                )
                for i in range(12)
            ),
            reverse=True,
        )[11][1]

    def open_time(start):
        end = max(max(start + 35 + 44 + 17, 55) + 28, 40 + 74) + 9
        return f"11:{((end + 19) // 20 * 20) % 60:02}"

    def room(cancel):
        x = "C"
        for cycle in ["CE", "EGD", "GF", "" if cancel else "FD", "DCF"]:
            if x in cycle:
                x = cycle[(cycle.index(x) + 1) % len(cycle)]
        return {"C": "Cedar", "D": "Dune"}[x]

    def medal(b):
        scores = {"Iris": [97, 90, 86, 84], "Plum": [91, b, 87], "Stone": [97, 95]}
        from statistics import median

        return max((median(s), min(s), n) for n, s in scores.items() if len(s) >= 3)[-1]

    def draw(mark):
        return {"AL": "Mara", "LA": "Eve"}[mark]

    def pages(n):
        return (
            "Jade"
            if sum(x % 11 != 0 for x in range(1, 89)) + 2 * (62 - 6) + n >= 200
            else "Coral"
        )

    def lineup(card):
        allowed = {
            p[0]
            for p in permutations("ABCDEF")
            if p.index("A") + 2 == p.index("B")
            and p.index("C") < p.index("D")
            and abs(p.index("E") - p.index("C")) == 1
            and p.index("F") in (0, 5)
            and p.index("D") != 4
            and p[0] != "A"
            and (not card or p.index("E") > p.index("C"))
        }
        return {{"C": "Cleo", "E": "Esme"}[x] for x in allowed}

    def unique(arr):
        return next(iter(arr)) if len(set(arr)) == 1 else None

    expected = [
        (place(0), place(20)),
        (draw("AL"), unique([draw("AL"), draw("LA")])),
        tuple({"D": "Dawn", "L": "Lake"}[election(n)] for n in (5, 7)),
        (unique(lineup(True)), unique(lineup(False))),
        (open_time(0), open_time(13)),
        (pages(8), unique([pages(7), pages(8)])),
        (room(False), room(True)),
        (medal(86), unique([medal(86), medal(88)])),
    ]
    validate(expected == [c[-1] for c in CASES], str(expected))


def panel():
    oracle()
    rows = {}
    keys = {}
    for i, (goal, parts, versions, values) in enumerate(CASES, 1):
        for j, suffix in enumerate("ab"):
            key = f"d{i}{suffix}"
            row, ids = make(i, goal, parts)
            pivot = ids[parts.index("@")]
            marker = f"[{pivot}]"
            lines = row["material"].splitlines()
            for n, line in enumerate(lines):
                if line.endswith(" @"):
                    lines[n] = line[:-1] + (
                        versions[j] if marker in line else versions[(n + i) % 2]
                    )
            row["material"] = "\n".join(lines)
            validate(
                len(source(row).encode()) < 110000 and "@" not in source(row), "bounds"
            )
            rows[key] = row
            keys[key] = {"target": values[j], "pivot": pivot, "records": ids}
        left, right = [rows[f"d{i}" + x]["material"].splitlines() for x in "ab"]
        delta = [a[:6] for a, b in zip(left, right, strict=True) if a != b]
        validate(delta == [marker] and values[0] != values[1], f"twin {i}")
    return rows, keys


if __name__ == "__main__":
    rows, keys = panel()
    for name, val in [("materials", rows), ("keys", keys)]:
        (HERE / (name + ".json")).write_text(
            json.dumps(val, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        )
    print({k: (v["target"], v["pivot"]) for k, v in keys.items()})
    print(
        min(len(source(r).split()) for r in rows.values()),
        max(len(source(r).split()) for r in rows.values()),
    )

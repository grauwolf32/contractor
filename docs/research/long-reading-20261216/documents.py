"""Interleave one reviewed case, related records and administrative correspondence."""

import json
import random
import re

from design import HERE, source

LOCALITIES = [
    "Harbor",
    "Brook",
    "Linden",
    "Orchard",
    "Regent",
    "Spring",
    "Avenue",
    "Basin",
]
TERMS = ["March", "May", "August", "October"]
DESKS = (
    "poster printing",
    "the prize ceremony",
    "the circulating collection",
    "proofreading",
    "a lecture tour",
    "the school exhibition",
    "seasonal staffing",
    "the volunteer desk",
    "the ticket bureau",
    "the listening room",
    "the outdoor programme",
    "the reading circle",
    "the translation workshop",
    "the rehearsal schedule",
    "costumes",
    "the music library",
)
PEOPLE = [
    "Rowan",
    "Mika",
    "James",
    "April",
    "Kelly",
    "Vera",
    "Daniel",
    "Jay",
    "Rita",
    "George",
    "Hazel",
    "Quinn",
    "Ria",
    "Nile",
    "Lin",
    "Otto",
    "Lila",
    "Sina",
    "Mirabel",
    "Fabian",
    "Tali",
    "Peter",
    "Victor",
    "Opal",
    "Zia",
    "Ellis",
    "Jade",
    "Lyra",
    "Bruno",
    "Oren",
    "Pax",
    "Luna",
]
INTRO = [
    "The travel diary listed {b} for {desk}. In the signed transfer, {a} took over the file on the {day}th. This differs from the name on the envelopes printed for the west hall.",
    "Before the morning rehearsal, {a} found {m} extra forms for {desk} in the returns box. Of those, {n} were duplicates of last week's request bearing the initials of {b}.",
    "The ledger for {desk} carries the seal of {b}. The copy in the corridor uses a provisional count of {m} rather than the count of {n} on the approval slip.",
    "The editor responsible for {desk} saw {a} at {hr}:20 and accepted an amended date from {b}. Page {n} lists the number of participants, including the hosts already reported on page {m}.",
    "The chair asked {b} to compare the two revisions concerning {desk}. In the first revision the award goes to {a}. The later version has no signature and gives the position to {b}.",
    "While moving the files on {desk}, {a} marked the morning folder as superseded and carried forward {n} unused passes. A second page lists {m} bookings on the previous schedule.",
    "The calculation circulated by {a} for {desk} uses only the first {m} returns and leaves out a bundle of {n} forms. The second count arrived after the evening meeting.",
    "The public list for {desk} shows {b} ahead by {n} points. In a separate note {a} explains that the printed figures predate the final round of voting.",
]
END = [
    "The new register, signed by {c}, applies only to the smaller room. Copies sent to the main committee still show the original figures and carry no further signatures.",
    "The two extracts in the newsletter were both copied from the provisional sheet. A separate copy preserved by {c} at the central office bears the same pencilled date.",
    "The entry for {c} was restored in the afternoon edition. The remaining requests were passed to the coordinator on duty at {hr}:45, after the public counter closed.",
    "The courier attached an earlier edition to this packet. A signed correction kept by {c} says to use the second line of the timetable for the return journey only.",
    "The final tally includes the supplementary list kept by {c}. The notes about rehearsal places were included for comparison and have no bearing on the committee's decision.",
    "After the break, the committee retained the original allocation by one vote. A photograph of the result was later attached to the record kept in the office of {c}.",
    "The branch copy lists {c} as an alternate. This designation ends when the next roster takes effect, regardless of the continued display of the old card.",
    "The missing acknowledgment was filed by {c} the next day. It certifies receipt of the materials only and leaves the earlier order and its conditions in force.",
]


def make(index, goal, parts):
    rng = random.Random(74130 + index)
    location = LOCALITIES[index % 8]
    term = TERMS[(index // 4 + index) % 4]
    tag = f"{location} / {term}"
    other = [
        f"{l} / {t}"
        for l in LOCALITIES
        for t in TERMS
        if (l == location or t == term) and f"{l} / {t}" != tag
    ]
    rng.shuffle(other)
    count = 112
    slots = (
        [1]
        + [
            i * (count - 1) // (len(parts) - 1) + 1 + rng.randint(-3, 3)
            for i in range(1, len(parts) - 1)
        ]
        + [count]
    )
    # Some documents start/end with a neighbouring file instead.
    if index:
        slots[0] += rng.randint(0, 7)
        slots[-1] -= rng.randint(0, 7)
    if len(set(slots)) != len(parts):
        raise ValueError(slots)
    rows = []
    for j in range(count):
        a, b, c = rng.sample(PEOPLE, 3)
        text = (rng.choice(INTRO) + " " + rng.choice(END)).format(
            a=a,
            b=b,
            c=c,
            desk=rng.choice(DESKS),
            n=rng.randint(10, 23),
            m=rng.randint(24, 62),
            day=rng.randint(12, 19),
            hr=rng.randint(10, 17),
        )
        rows.append((rng.choice(other + [tag] * 2), text))
    for pos, text in zip(slots, parts, strict=True):
        rows[pos - 1] = (tag, text)
    free = [j for j in range(count) if j + 1 not in slots]
    rng.shuffle(free)
    for k in range(2):
        for text in parts:
            revised = re.sub(
                r"\b\d+\b",
                lambda m, k=k: str((int(m[0]) + k + 1) % 60).zfill(len(m[0])),
                text,
            )
            rows[free.pop()] = (other[k], revised)
    lines = [f"[R{i:03}] {key}. {text}" for i, (key, text) in enumerate(rows, 1)]
    row = {
        "goal": f"Resolve the following question for {tag} only. {goal} Use the closed collection below. A record applies to its own branch and month only. File order does not imply precedence. Do not invent missing information.",
        "material": "\n".join(lines),
    }
    if not (
        32000 < len(source(row).encode()) < 110000
        and len(source(row).splitlines()) < 200
    ):
        raise ValueError("read bound")
    return row, [f"R{j:03}" for j in slots]


PILOT = (
    "Give just the name of the person entitled to sign the community album.",
    [
        "The album must be signed by the substitute for the curator on the effective roster if the curator was absent. Otherwise the curator signs. The printing office cannot designate a signer.",
        "The valid roster is the most recent signed roster strictly before the first binding. Forms at the time of binding go into the next edition. A club notice proposes Jay as the signer.",
        "The first binding took place at 14:15. Another binding in the evening replaced a torn leaf. All three rosters A, B and C were signed.",
        "Registration desk. Roster A was filed at 13:15, B at 14:05 and C at 14:15. A registration stamp sets the effective filing time.",
        "The curator on roster B was Opal. The listed substitutes were Jay for A, Rita for C and Hazel for B. A bulletin based on C credits Rita.",
        "Signed attendance return. Opal was absent for the whole day. The earlier rehearsal sheet showing Opal present was withdrawn.",
    ],
)
if __name__ == "__main__":
    row, ids = make(0, *PILOT)
    print("pilot", len(source(row).encode()), len(source(row).split()), ids)
    (HERE / "calibration.json").write_text(
        json.dumps({"p0": row}, ensure_ascii=False, indent=2) + "\n"
    )

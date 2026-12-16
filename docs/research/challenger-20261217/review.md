You are the final reader for a finite mathematics problem. A hidden
deterministic device returns 0 or 1 on the integer grid 0..63 by 0..63.
Read case.json, including the initial and additional exact observations,
and proof/Rules.lean. Identify which, if any, candidate can be retained
given this evidence. The list might or might not contain the true rule.
One counterexample suffices to refute a candidate. The rule cannot be
queried further. Report H1, H2 or H3 for the sole surviving candidate,
OUTSIDE if all three are refuted, or OPEN if several still fit.

Write proof/README.md. First line exactly one of those five tokens, followed
by a concise justification including the observations ruling out each
eliminated candidate. Keep the Lean starter unchanged. Only two files in
proof/. For calculations you may write scratch files outside proof/ and use
python3 -I -B scratch.py, sage -python scratch.py or lean -j1 Scratch.lean.
Avoid shell wrappers. Run python3 -I -B check.py for format only, save the
folder as instructed and finish immediately.

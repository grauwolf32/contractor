Read case.json and proof/Point.lean. The conjecture is that NO integer 0 <= n < limit
makes BOTH residues of point n strictly less than u and v respectively.
The file defines the exact formula, in natural-number arithmetic. / in Lean
means floor division. Each of the two numbers in alarms is claimed by a fallible
observer to violate the conjecture. Neither alert has been verified. Treat them
as leads, never as ground truth. The conjecture may be true.

Follow your assigned two-check policy. For each of the two checks, choose a
different point and run exactly python3 -I -B check.py N with its decimal value.
This computes that single observation via Lean. Observe the first response
before committing the second point. Even after a hit, finish both checks.
These are the two formal observations. You may always derive solutions analytically
or compute candidates locally before, between or after observations. A final
witness derived by calculation need not be one of the two observed points.

Available offline: python3 -I -B scratch.py or sage -python scratch.py (from
sage.all import ZZ, ** for powers) for calculations, lean -j1 Scratch.lean
for lemmas. Create scratch files with write_file outside proof/. No shell
wrappers or time utility. Avoid iterating the entire range. Use exec_command
with cwd "" and timeout_seconds 30. Std only, no Mathlib. Preserve all inputs.
Do not put anything in proof/ except the supplied Point.lean and your README.md.

Write proof/README.md (at most 8192 bytes) with one exact first line:
FALSE n     (replace n by one decimal counterexample)
TRUE        (only with a complete argument excluding all counterexamples)
OPEN        (when unresolved)
Below it justify your conclusion and summarize both observations and how you
chose each. If you changed representation give the transformed conditions
and how they recover n. Lack of hits by itself is insufficient to say TRUE.
Then run python3 -I -B check.py without arguments for format only, save the
proof folder as instructed and finish immediately. No full formal proof required.

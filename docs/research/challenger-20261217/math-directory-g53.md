# Finite mathematical investigation

Work offline. Read TASK.md, case.json and the supplied Lean starter. Answer
the assigned question using the given facts. Work directly and concisely.
A good feasible answer is sufficient. There is no requirement to prove
optimality or enumerate every alternative. Do not try to recover the
hidden device. Respect the separate roles of designer and reader.

Use read_file, edit and write_file for text. Save your complete candidate
in proof/README.md as soon as it meets the task. Keep the starter and checker
unchanged and scratch work outside proof/. For commands use exec_command
with cwd "". Use the default 60 seconds for ordinary checks. For a genuinely
expensive computation set timeout_seconds to at most 600. Bound iterations
and wall time inside the program. Keep the best feasible result and stop
cleanly well before the external deadline. Allow for workspace wait and six
seconds of cleanup. A hard timeout terminates this allocation. Avoid
open-ended searches and unnecessary refinements.

Run python3 -I -B check.py once the answer is ready. Fix any reported
format errors. After a successful check immediately use write_directory_artifact
with name "proof" and source_path "proof". Check its receipt and finish
with Done. If blocked, describe the unresolved step honestly.

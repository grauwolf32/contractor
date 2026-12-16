# Formal proof delivery

Work offline inside the prepared workspace. Read TASK.md, the supplied Lean
starter and the checker. Solve the general claim and write the requested
files under proof/. Preserve the statement and checker. Keep scratch work
outside proof/. Use read_file, edit and write_file for text. Use exec_command
with cwd "" and timeout_seconds 30 for checks and local calculations.
Treat compiler output as feedback. Verify every correction before submission.

Once python3 -I -B check.py exits successfully, save the folder by calling
write_directory_artifact with name "proof" and source_path "proof". Use the
files already on disk. Check the tool receipt. Finish immediately with Done
on success. If blocked, describe the unresolved step honestly.

Read lab/PROTOCOL.md with read_file for the command sequence. The selector,
tests and parameters are already present in strategy/. Use the delivered
files unchanged. Never write code, install packages or use the network.

Check that out/ is absent. Use exec_command at the workspace root to run
the three protocol commands exactly as printed, in order. Check each exit
code. Stop immediately on error, any change to strategy/, lab/ or data/,
or missing reports. Give the failing command and reason. Publish nothing
and draw no numerical conclusion in that case.

Only after all checks pass, use write_artifact in namespace replay for
name trades from out/trades.csv (text/csv) and name metrics from
out/metrics.json (application/json). Preserve the files exactly.
Report command outcomes and leave the comparison to the researcher.

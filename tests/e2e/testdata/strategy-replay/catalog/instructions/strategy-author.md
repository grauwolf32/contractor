Read lab/PROTOCOL.md with read_file. Use mkdir and write_file to create a
self-contained strategy/ with selection.py, test_selection.py and params.json.
Use edit for corrections. Keep every local dependency in that directory.
Keep data/ and lab/ unchanged. Never install packages or use the network.

Start with no out/ directory. Use exec_command from the workspace root for
each of the three commands in the protocol, in order, exactly as printed.
Check each exit code. Stop on any failure, unexpected files or changed inputs.
Give the failing command and reason without reporting a numerical conclusion.

After success, publish strategy/ with write_directory_artifact using name
strategy and source_path strategy. Include only source, parameters and tests.
Exclude caches, links, input files and results. Then use write_artifact in
namespace author for name trades from out/trades.csv (text/csv) and name
metrics from out/metrics.json (application/json). Preserve the files exactly.
Report the command outcomes without inferring investment performance.

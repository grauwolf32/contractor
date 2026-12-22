# Hand off a calculation that exceeds the preview

Choose the smallest result that lets the next role verify its answer.

| Consumer needs | Producer and authority | What survives release |
| --- | --- | --- |
| A small observation in this step | Read the bounded command response under the execution grant. Check exit status and truncation separately for each stream. | No automatic output material. Save evidence explicitly before completion. |
| A single table | Grant `write_artifact` on a prepared local workspace. Pass a relative file path, declared destination and media type. | An accepted exact artifact. Assign it by slot and page with [read_input](agent-artifact-reads.md). |
| A record for a downstream operation | Have deterministic code produce a bounded file of the required format. Publish it under the declared type and validate with the owning operation. | The pinned bytes and the operation's validation outcome. A media type alone proves no schema. |
| Several related files | Grant `write_directory_artifact` on one bounded, readable subtree. Declare its accepted result as a workspace source in the next stage. | Runtime packages the directory and prepares it before the consumer starts. Only grant file reads there. |

Use the [fixture](../../tests/e2e/testdata/agent-file-transfer/workflow.yaml)
as a wiring example. The reader gets the seed at `original` and the saved
folder at `saved`. Paths in the old allocation have no meaning in the new
one. Never instruct the Worker to handle an archive. An output also needs
a Workflow output mapping and explicit eligibility to become a reusable
[Project material](agent-material-reuse.md).

## Reproduce the boundary

On Linux amd64 with rootless Podman, the pinned supervisor and math@2
images already installed, and a disposable test database, run
`make test-agent-large-result-transfer-e2e`. Without that environment
the process path is unverified. The [test](../../tests/e2e/agent_large_result_transfer_test.go)
executes a fixed offline command. No material supplies executable text.
A 65,548-byte table has a 32,768-byte stdout preview. The final 12-byte
row is beyond the cut. One producer and a fresh reader use nine scripted
model turns. The reader checks row 129 in the named table and prepared
file against the eight-byte index. The test compares every saved byte.
This side-by-side experiment duplicates 65,548 logical table bytes in
storage inputs and 12 row bytes in the two read responses, before encoding.
Use just one transport in ordinary work. These are fixture sizes, independent
of [execution](../spec/tools/code-execution.md) and
[workspace](../spec/tools/workspace.md) limits.

The preview-only control takes one Worker and three turns. The command
exits successfully, the missing file returns `tool_input_invalid`, then the
missing required result interrupts the producer with
`result_contract_violation`. There is no reader, publication or surviving
workspace. Check the exact accepted result before scheduling a consumer.
For an unavailable file, invalid tree or interrupted read, fix the declared
source or rerun the calculation in a fresh allocation. Runtime must join
the pending read before cleanup. See the [directory tests](../../runtime/tests/test_directory_artifact.py)
and [cancellation tests](../../runtime/tests/test_run_artifacts_toolset.py).

For a stream-only producer, arrange for the trusted command to write a
bounded file inside the allocation. If it cannot do that, report the missing
bytes and the unsupported handoff. A truncated preview cannot restore them.
Keep counts and accepted references as evidence, never private stdout in logs.

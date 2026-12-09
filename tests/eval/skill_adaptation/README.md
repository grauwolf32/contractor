# First-slice Skill qualification

Nine synthetic, passive cases exercise the ordinary finding-collection reader
and the two-archive source reader. `recipe.py` authors fixtures and validates
finding collections with the production decoder. Six cases distinguish source
composition, a missing capability bridge, incompatible tenant/baseline,
consumed authentication state, sibling variants, and an attributed supplied
sequence. Three cases cover a narrow ownership fix with independent siblings,
a cosmetic edit, and an unavailable policy helper.

Private expectations are written separately to `private-rubric.json`. They are
never uploaded as Run inputs. Native human-review rubrics use the existing
private Eval partition; this script never submits a human verdict.

`native.py` uses the existing Playground public client and Contractor's native
EvalCoordinator. It does not dispatch members itself. Both arms select the
**same** Workflow, tools, Skills and configured model. One repetition across
two identical arms gives two observations per case (18 formal members). This
is qualification, not a causal A/B comparison or a general benchmark. Human
quality stays unscored until an actual authorized human review; attributed
agent reading belongs in the research report.

Use a new task-owned output folder and explicit API/token/SDK paths. The demo
must already contain the opt-in caller dependencies and the two qualification
Workflow identities. The latter preserve the shipped method and select the
stand's current worker/summarizer model policies, rather than silently selecting
a different model through the shipped development policy. Install/restart the
existing catalog through its operator procedure; do not launch another stand.
The 2026-12-09 exact Workflow snapshots are retained in the research evidence.

```sh
PYTHONPATH=runtime/src runtime/.venv/bin/python tests/eval/skill_adaptation/recipe.py --output /tmp/skill-cases
PYTHONPATH=runtime/src runtime/.venv/bin/python tests/eval/skill_adaptation/native.py prepare \
  --folder /path/to/owned-campaign --playground /path/to/security-playground \
  --token-file /path/to/owner-token --demo /path/to/existing-demo
```

Run `pilot` with the same folder/SDK/token arguments. It is a separate ordinary
Run and must succeed, release, and deliver actual debug files before `start
--family chain` or `start --family patch`. Native plans freeze concurrency at
4, the expected matrix and budgets. `collect --family ...` reads existing
native membership, Run outputs, Skill forks, traces and cumulative cost; it
does not resubmit failed members. Keep every failure, missing observation and
unrun member in the report. Compare actual fork digests to native prepared
Skill pins and inspect trace spans, rather than equating a package fork with
successful Skill disclosure.

The script rejects changed current models, selected source metadata, fixtures,
rubric and implementation. Transport or command uncertainty is reconciled
through retained native receipts, not by inventing a second execution.
Successful preparation is not a quality pass. Target actions, active HTTP
transport, live Audit execution and HTTP session/race skills are outside this
passive chain/patch campaign.

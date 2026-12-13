# Local evaluation configurations

Historical comparison tests explicitly stage [retired manifests](../../tests/internal/catalogtest/)
together with the current catalog. Check the exact selectors of a comparison
before running it. An entry in `catalog.lock.json` alone cannot provide a
missing Workflow or AuditProfile.

These opt-in manifests are outside the default catalog. Publish a selected
ModelPolicy through the Configuration API and select its exact identity in
`executionConfig.workers.modelPolicy` for an individual Run.

`worker-qwen38-eval@1` retains the historical Qwen3.8-27B sampling experiment.
Its `worker-model` alias follows the Gateway route, currently OpenRouter
GLM-5.3-Flash; the profile name does not pin model weights. Compared with the
current `worker@1`, it uses temperature 1.0 instead of 0.6 and limits each response to 16,384 instead of 32,768 output
tokens. Its other policy fields match. The 16,384-token limit preserves the
V53-002 experiment's historical setting; this is not a temperature-only
comparison with the current Worker policy or a general replacement for it.

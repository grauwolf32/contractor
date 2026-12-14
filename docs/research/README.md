# Research

[Documentation index](../README.md)

[Целевой исследовательский цикл и задачи](../proposals/0067-research-cycle.md) · [Реализованный выбор проверки](../spec/execution/server-operations.md#sop-r29)

[G12 · Первый различающий вопрос и цена порядка](g12-question-order-20261214.md) · [Входы для пересчёта](evals-map/evidence/g12-question-order-20261214.json).

[F01 · Проверка поведения исторической версии редактора](field-text-edit-20261214.md) · [Измерения](evals-map/evidence/field-text-edit-20261214.json) · [Отдельный выбор сервером по прогнозам Worker](field-research-select-20261214.md).

[Eval research map](evals-map/index.html) connects conducted experiments,
repeats, observed lessons and next checks. Its [maintenance guide](evals-map/README.md)
identifies editable inputs and the build command. The map is a non-normative
synthesis; original reports and evidence retain their native conclusions.
The [December 1 short-study summary](short-studies-20261201.md) preserves the
imported external results with source digests.

[Исследовательские циклы до v31, 13 декабря 2026](research-cycle-program.md) ·
[Сводные данные серий](evals-map/evidence/research-cycles-20261213.json).
Сравнение с простым циклом на синтетических задачах и отдельные проверки на демо.

[Один источник для evidence, fact и finding, 13 декабря 2026](operation-publication-20261213.md) ·
[Результаты 24 запусков](operation-publication-20261213/results.json).

[OpenAPI и LikeC4 по коду ownCloud, 13 декабря 2026](ocis-documentation-20261213/README.md) ·
[Как измеряли покрытие](ocis-documentation-20261213/method.md).
Сравнение двух версий Workflow на Go-коде без готовых схем.

[Серверные операции и качество OpenAPI и LikeC4, 13 декабря 2026](server-operations-20261213/README.md) ·
[Разбор документов по исходникам](server-operations-20261213/quality.md).
Четыре A/B на Widget Service и отдельная проверка десяти операций Server.

[Длинные циклы и память, 12 декабря 2026](trace-accounting-20261212/README.md) ·
[Результаты по четырём профилям](trace-accounting-20261212/results.md).
Автономная проверка воспроизводит восемь позиций и 203 Run по числовому журналу.

Dated reviews that open or deferred tasks still cite as context, and the
backlog of planned experiments. They are
non-normative: accepted contracts belong in the [specification](../spec/README.md)
and implementation status in the [task files](../../tasks/). A historical report
does not establish current behaviour. Reports of finished work move to [historical documents](../history/README.md)
once no open task needs them.

Each report starts with its date, the revision it reviewed, its scope and
outcome, then a dated *Status* section that says what is still open and which
task owns it. The findings below that section describe the reviewed revision.

| Report | Cited by |
| --- | --- |
| [Дополнительные направления упрощения — 2026-10-31](2026-10-31-further-simplification-candidates.md) | Предложения по ExecutionConfig, Studio и Evals; модельные Planner и Worker сохраняются по решению пользователя |
| [Исследование сложности Contractor — 2026-10-31](2026-10-31-architecture-simplification-research.md) | ADK, SARIF и удаление Sweep выполнены (V425-031/032/033, предпосылка V425-035); Allocation — V425-034; остальные сокращения остаются предложениями |
| [Database schema review — 2026-10-03](2026-10-03-database-schema-review.md) | The [schema reduction plan](../plans/2026-10-04-schema-reduction.md), V365-016 and the [database ERD](../spec/database-erd.html) |
| [Code review of main — 2026-10-04](2026-10-04-code-review.md) | V341-001, V347-001 |
| [Maintenance backlog — 2026-10-09](2026-10-09-maintenance-backlog.md) | V261-001, V341-001, V347-001 |
| [`main` branch protection request](2026-10-09-main-protection.json) | V347-001 |
| [v2 research hypotheses — 2026-10-23](2026-10-23-v2-research-hypotheses.md) | Experiment planning; no task yet |
| [Server and Runtime review — 2026-10-23](2026-10-23-server-runtime-review.md) | V407-001 … V407-038 completed except V407-036 (archived); disposition ledger recorded; follow-ups V414-001 … V414-027 open; exit V407-039 in progress until `make release-verify` passes |
| [SQL and schema review — 2026-10-23](2026-10-23-sql-review.md) | V409-001 … V409-013 (milestone `sql-review-2026-10`) |

Evaluation methodology lives in the [portable evaluation specification](../spec/evals/format.md),
the [instruction-evaluation fixtures](../../tests/eval/agent_instructions/README.md)
and the [live-model evaluation commands](../testing/live-models.md).

- [Пилот узкого checker и продолжения Audit, 11 декабря 2026](narrow-audit-cycle-evaluation-20261211.md):@4/@5 на той же Qwen,8 released members;inconclusive из-за инфраструктуры и неполного учёта.
- [Атрибуция прерываний и квалификация повтора, 11 декабря 2026](narrow-audit-infrastructure-20261211.md): все5 отказов R1 на cloudru2; отдельный4/4 smoke с бюджетом и received traces.
- [R2 с бюджетным контекстом, 11 декабря 2026](narrow-audit-budget-repeat-20261211.md): все8 исходных участников и85/85 Runs завершены;24/26 против20/25 корректных выводов при почти равных полных tokens. Смешанный admission12→1 сохранён; нового повтора нет.

- [Длинный source cycle и compaction, 11 декабря 2026](long-source-cycle-evaluation-20261211.md): два multi-file проекта, общий checkpoint32k, тот же Qwen/concurrency1; квалификация8/8, formal protocol закреплён до dispatch.

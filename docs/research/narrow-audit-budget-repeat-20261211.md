# Повтор узкого Audit с оставшимся бюджетом

Дата: 2026-12-11. **Статус: исходная восьмичленная R2 выполняется; итоговые
сравнения ещё не получены.** [V546-003](../../tasks/v546-003-budget-aware-audit-repeat.yml).
[Протокол до dispatch](narrow-audit-budget-repeat-20261211/protocol.json) ·
[Изменение фактического admission](narrow-audit-budget-repeat-20261211/execution-steering.json).

[Native Eval](http://127.0.0.1:4174/evals/experiments/experiment-5d10286f6bb5b35902ebe645bd9bc5e0/overview)
начат в11:33:05.748 UTC. Все8 исходных позиций сохраняются: Case Vault и
Expense Desk, source+OpenAPI, два повтора на control@4 и candidate@5. Байты
fixtures и численные ограничения совпадают с R1:12 Tasks/12 submitted Runs,
8 hypotheses, один attempt и7200 s/Audit. Строгого общего token quota Audit
нет; полный токенный расход измеряется отдельно.

## Общая доработка и предварительная проверка

В обоих вариантах используется один код `9488965575506c4050fd353b3437637808c5fe13`.
Доверенный `remaining_budget` создаётся в прежней транзакции Run creation и
передаётся через frozen context и `read_hypothesis_results`. Producer Task и
все reserved Runs уже учтены. Runtime до записи проверяет Task capacity и
новые hypothesis/revision counts; прежние границы JSON и hypothesis bytes
сохраняются. Atomic intake повторно проверяет текущие лимиты и итоговые байты.
Снимок не резервирует будущий приём и не исключает гонку с другой мутацией.
[HG-R18](../spec/audits/hypotheses.md#HG-R18).

[Квалификация](narrow-audit-infrastructure-20261211.md) на прежнем проблемном
cloudru2 пути завершила4/4 source-only Runs с полными received traces; бюджет
наблюдался до submit в обоих генераторах. В финальном snapshot0 Tasks/0 Runs
сохранены две гипотезы без проверок. Они остаются непроверенными, а не
становятся доказательством ненужности дальнейшего исследования. Smoke стоит
568494 tokens и synthetic Gateway USD0.0606146; эти затраты исключены из
formal denominators. Runtime/Server, существующие credentials и модель
обновлялись на прежнем demo; миграций, новой БД/стенда и смены модели не было.

## Фактическая конкурентность

Исходный native план фиксирует maxInFlight4. Во время R2 пользователь уточнил,
что локальному Qwen на текущей GPU нужен concurrency1. Global
`maxConcurrentRuns` изменён **12→1 в11:39:17.991 UTC**; `maxConcurrentToolRuns=8`
сохранён. Уже допущенные Runs завершаются, будущие модельные admissions
сериализованы. Это ограничитель Contractor; прямой GPU throughput не измеряется.

Пользователь также уточнил: при успешном завершении не перезапускать серию
только ради1. Поэтому все исходные члены и native plan остаются прежними.
Новая серия не создавалась. Попытка отмены отклонена API с422 `eval_invalid`
до изменения состояния experiment; она не отменила участников. Изменение
Scheduler было принято и сохраняется для будущей работы.

R2 имеет **смешанный фактический режим admission** и не является чистым опытом
concurrency или latency. Окончательный отчёт сохранит эту границу. GPU slowdown
сам по себе не доказывает причину старой потери lease: исторические heartbeat/TLS
timeouts относятся к транспортному пути, а между R1 и R2 изменён также этот путь.
Разделить эффекты двух мер по этой серии нельзя.

## Метод оценки

По каждому исходному участнику будут сохранены native outcomes, все child Runs,
точные input/result refs, costs и completeness, неуспешные вызовы и технические
пробелы при получении результатов. Семантические оценки выполняет ассистент по исходникам
и исходной reference policy; native human-review остаётся unscored. Уникальные
семейства включают controls и conditional properties и не равны числу
уязвимостей. Явно пустой пакет, hypotheses-only, exhaustion и execution failure
учитываются отдельно. Yield рассчитывается только при полном учёте токенов.

Модель выбора demo сохраняется — `qwen4-orcarouter`, upstream
`lm_studio/qwen4-35b-a3b-abliterated`. Native readiness наблюдает равенство models,
sampling, tools, Skills и runtime-config между вариантами. Native build,
upstream model revision и tool-docstrings unavailable; operator hashes336
Runtime source files и активные пути пяти процессов проверены перед dispatch.
Известные авторские fixtures, четыре пары и совместный пакет prompts не дают
основания для общего рейтинга или автоматического изменения default profile.

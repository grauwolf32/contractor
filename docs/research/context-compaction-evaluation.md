# Context compaction: live-исследование

## R7: корректный поздний формат, все 30 исходов

Новая серия завершена: **30/30 выполнены и scored**, 26 succeeded, 4 failed,
**17/30 end-to-end pass**. Три фиксированных класса, пять повторов на сторону,
OpenRouter concurrency **4**, debug `facts-ab-debug`; native Run overlap peak4.
Server `eb44977dc`, Runtime `9d1d3443a`, ADK2.15.0 и модель сохранены на всю
серию. Старые R6 identities/оценки не переписывались.
[Freeze](../../tasks/evidence/v500-009-freeze-r7-demo-20261128.json),
[все 30 исходов, selected hashes, native views и coverage](../../tasks/evidence/v500-009-results-r7-demo-20261128.json).

| Вариант | Succeeded | End-to-end pass | Известные tokens | Известные model/tool calls | Известные USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Controlled compact |14/15|11/15|1220369, complete|183 /174, complete|0.1985826821, complete|
| Experimental masking |12/15|6/15|4945229, lower bound|299 /467, lower bounds|0.4078446194, lower bound|

Native verdict остаётся **inconclusive**: полны12/15 quality pairs и14/15 token
pairs. Denominator каждой стороны остаётся15, все неудачи и известные расходы
включены. В одном masking member token/call/tool/cost coverage partial;
**6165598tokens и USD0.6064273015 — нижние суммы серии**, а не полный расход.
Cache usage unavailable. Reported USD на end-to-end pass:0.01805 для compact
и как минимум0.06797 для masking. Точную общую экономию из неполной серии
не выводим; native metric pair views и условные интервалы сохранены в evidence.

Поздний вопрос действительно активирован в13/15 compact и15/15 masking.
В compact получены12format-pass и12content-pass, в masking —11и11;
дополнительно есть2/1 format/content failures и1/3 not_evaluated из-за отсутствия
итога. Эти числа не подменяют activation: один successful compact Run не дошёл
до checkpoint/вопроса, ещё один compact Run failed до итогового ответа.
**Среди23 schema-valid поздних ответов нет неверного фактического ответа**;
это условное наблюдение на fixtures, не доказательство отсутствия ошибок памяти.
Ошибки основной структуры, constraints, factual support и OpenAPI считаются
отдельно. Сравнивать нулевые format-confounded R6 scores с R7 как причинный
выигрыш качества нельзя: это разные immutable серии, runtime/normalizer и budgets.

Native compaction и полезное действие после checkpoint подтверждены в13/15
compact Runs; archive retrieval был один раз. Masking — экспериментальная
проекция tool observations, без native compaction;15/15 имеют продолжение после
маскирования. Ни один вариант не является обычным full-context `none` baseline
на тех же трёх кейсах; такой baseline и длинный stress input остаются предложением
для следующего исследования, не результатом текущего.

[Длинный negative-memory/masking Run](../../tasks/evidence/v500-009-r7-deadline-observation-20261128.json)
дошёл до абсолютной30-минутной Stage границы. Новые journal-фазы показывают
полученные ответы и новые request cycles до завершения, затем отмену ожидания
HTTP headers в20:49:33UTC, успешный joined stop/flush в20:49:35UTC.
Allocation released, все четыре Runtime incarnation сохранились; fencing не было.
Worker сохранил2114745известных tokens,72model calls,147tool calls и105tool failures.
Native measures partial: один direct call без usage и отсутствующая executor
scope не выдаются за нули. Reported cost0.15804799USD partial,71priced calls из72.
Consumer остановился с `usage_incomplete` после всех30 участников; затем
experiment штатно finalized. Это не повтор старого R6 молчания/cleanup-timeout.
Причина старого зависания остаётся неустановленной.

[Дополнительный разбор tool errors](../../tasks/evidence/v500-009-r7-tool-input-observation-20261128.json)
объясняет наблюдаемую повторную работу: в сохранённых spans есть 103 ошибки
`read_artifact` типа `ToolInputError`, код `tool_input_invalid`, retryable=false.
Из них 69 смешивают cursor с другими параметрами выбора, 33 используют
недействительный либо истёкший cursor, одна не задаёт обязательный selector.
Это ошибки входов инструмента; storage failure или artifact conflict здесь
не наблюдались. Native report содержит 105 tool failures против 103 в spans;
разница двух событий остаётся неатрибутированной. Корректирующая гипотеза для
следующего исследования — сохранять cursor/envelope metadata при masking и
ограничивать повтор одинаковых invalid-input действий. Это предложение,
а не доказанная причина старого R6 зависания или изменение frozen R7.

Debug coverage доступен для30/30,1243unique spans; collector gap не обнаружен.
Bounded journal reader имел отдельный line cap, отмеченный в deadline evidence;
позднее новое окно полностью охватило отмену и cleanup. SDK projection digests
не считаются транспортными байтами; общие source/lock pins не доказывают
идентичные бинарники, provider weights или checkpoint replay.

## После серии: лимит в Workflow и параллелизм 8

По решению пользователя для новых серий в демо сохранён admission8; завершённые
R6/R7 и OpenAPI-пилот остаются со своими frozen4 и прежними deadline.
Новая настройка `spec.stageTimeoutSeconds: 3600` задаёт час на каждую попытку
Stage от admission, включая retry/resume. При пропуске действует Server default
30 минут. Summary continuation дополнительно применяет свой меньший cap;
физические Worker requests остаются 15 минутами, cleanup/heartbeat независимы.
[Доказательство на существующем демо](../../tasks/evidence/v500-020-workflow-timeout-demo-20261129.json):
один естественно завершившийся Run, exact Workflow/Stage snapshot3600,
3599450ms оставшегося invocation allowance при первом transport request,
11 debug spans, обязательный опубликованный output,8068tokens и
USD0.0012651275 complete. Это проверка передачи deadline, не час ожидания;
точные границы/retry/resume/summary проверены с injected clock и PostgreSQL.
Server/UI source3ac45fb51455 включает main3fdc, Runtime source9d сохранён.
Позднее замеченный main debd29ea9 с отдельной незавершённой V497-005 в этот
срез не включён. Модель и schema4 сохранены.

## Source-backed OpenAPI pilot: все10 исходов

На одном фиксированном FastAPI source fixture выполнены пять повторов на
сторону, seed500014, debug и concurrency4 на существующем демо. Приложение
из ZIP не запускалось. Новые immutable Workflows сохраняют одинаковый builder,
его instruction/tools/model и full-context/no-summary режим; candidate добавляет
существующую validation/minimal-repair Stage. Исходный builder уже может
сам вызывать `validate_openapi`.
[Freeze](../../tasks/evidence/v500-014-freeze-demo-20261128.json),
[все10 outcomes и native views](../../tasks/evidence/v500-014-results-demo-20261128.json).

| Вариант | Succeeded | End-to-end pass | Tokens, complete | Model calls | Tool calls | USD, reported/complete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Builder, без дополнительной Stage |5/5|4/5|1285124|113|173|0.0529148440|
| Builder → validation/minimal repair |5/5|5/5|1746486|161|263|0.1267307490|

Candidate потратил на35.9% больше tokens и примерно в2.40раза больше reported
USD. Native verdict — **regressions** при закреплённом требовании token ratio≤1;
все пять quality/token pairs полны. Это наблюдение на одном fixture,
а не оценка общего выигрыша качества или выбор defaults.

Единственный baseline quality-fail — два Vacuum warnings `oas3-missing-example`.
OpenAPI structure, source routes/statuses/provenance прошли; фиксированный
quality check дополнительно требует отсутствие retained Vacuum issues,
включая warnings. Эти предупреждения не означают невалидность OpenAPI schema.
Все десять artifacts опубликованы и независимо проверены, ошибка не скрыта
успешным Run state. Source checks не доказывают полную семантическую
эквивалентность всех response models.

Всего наблюдались29 действительных `validate_openapi` tool returns, из них10
в добавленной validator Stage. Repair mutation между неуспешной и успешной
проверкой, fresh Stage retry и summarized continuation **не активировались**.
Поэтому этот пилот доказывает исполнение validator/composition и цену
дополнительной стадии, но не live-восстановление через repair/summary/retry.
Summary/empty compactor retry отдельно покрыты process regressions ниже.
Debug coverage доступен для10/10,755unique spans, collector/forwarding gaps нет;
all-known usage и reported prices complete, cache usage unavailable.

Операционный старт однажды остановился до первого submit из-за отсутствующего
Go в PATH независимого validator builder. Все10 native members оставались
`not_submitted`; это сохранено в evidence. После исправления PATH исполнялись
те же закреплённые участники, без замены или повторения model outcomes.

## Исправления и диагностическая проверка после R6

Research-ветка обновлена от `main` до `92e15b916`. На том же демо работают
Server/UI `eb44977dc` (UI0.11.51) и четыре Runtime `9d1d3443a`; их полный
source/lock/control closure проверен. Migration4 применена после восстановления
backup в disposable PostgreSQL и сверки прежних бизнес-полей/строк, файлов и
последовательностей. Проверочная база удалена, recoverable backup сохранён.
Все120 выбранных R6 результатов и execution views совпали после обновления;
модель GLM5.3Flash и reasoning defaults сохранены.
[Проверка обновления](../../tasks/evidence/v500-main-refresh-demo-20261128.json).

Normalizer `contractor-output@5` сохраняет известные subtotal и читает direct
phase flags как coverage; фазы не прибавляются к usage повторно. Неполный
input/output/total bundle не позволяет назвать token measures complete:
положительные известные subtotal получают partial, unknown-only — unavailable.
Отдельный summarizer учитывается один раз. Это покрывает main, compaction,
finalization и Server Planner; известный rejected response/budget failure
settles usage, pending/cancelled call оставляет gap. История @4 не пересчитывается.

[Два новых диагностических участника](../../tasks/evidence/v500-011-012-demo-debug-usage-proof-20261128.json)
прошли на демо с debug, отдельно от quality-scoring:

| Диагностика | Итог Run | Известные tokens | Calls | Coverage |
| --- | --- | ---: | ---: | --- |
| Обычное завершение | succeeded/released |55139|8|complete|
| Отмена следующего запроса после известного usage |cancelled/released|28516|6|partial, один direct call без usage|

Native collector в обеих проекциях использовал exact digest normalizer@5.
В первом Run восемь пар Gateway/completion response IDs связаны с теми же
call/allocation/trace IDs в реально доставленном OTLP. Сохранено20 и17 unique
spans; в обоих Runtime journal сообщает `flushSettled=true`,
`flushSucceeded=true`. Четыре incarnation сохранились. Cache usage unavailable,
отменённый subtotal не является полным расходом.

Позднее обнаружена и исправлена ошибка приватного journal-reader: kernel UUID
с дефисами не совпадал с32hex `_BOOT_ID` journald. Прежние remote zero-row
ответы не доказывают отсутствие логов или полный охват remote источника.
Локальные события двух диагностических Runs, их native usage и фактический
OTLP остаются действительными. Новая immutable версия reader и новое
операционное окно дали реальные строки обоих remote units; целевой local2 Run
дал78correlated events. Это проверка исправленного чтения, а не remote
inference smoke. Новых model calls для неё нет.
[Поправка охвата, exact delta и hashes](../../tasks/evidence/v500-019-journal-reader-correction-20261128.json).

Новая bounded journal-диагностика разделяет assembly, recovery, transport,
decode, usage, close и owned joins; перед fencing сохраняет безопасные
pending task/frame имена. Она не меняет deadlines, joined cleanup и code70.
**Точный ожидавший owner старого R6 зависания остаётся неустановленным**;
успешный smoke не доказывает устранение неизвестной причины.

Обязательный output после summarized continuation уже проверен существующим
process-test через реальные Server/Runtime/PostgreSQL. Добавленный regression
проверяет `empty_output` compactor → fresh Stage retry → опубликованный result:
ровно2 Stage attempts,22550tokens/12calls; два пустых compactor ответа
исчерпывают2attempts без output,12880tokens/6calls. Все известные charges
сохраняются. Это reuse штатного bounded retry, без silent retry в одной
invocation. [Детерминированные проверки](../../tasks/evidence/v500-corrective-verification-20261128.json).

Дополнительный полный `make test-e2e` остановлен общим75-минутным Go timeout:
73 корневых теста прошли, последний summarizer-root выполнялся2m13s и только
начал очередной1s subcase; отдельных assertion failures не было. Последний
root отдельно прошёл за204.37s без skips. Таким образом все74 обязательных
process roots проверены в двух invocations; **исходный полный gate остаётся
failed**, полный `release-verify` не заявляется. Штатные CI process-shards
имеют отдельные bounds; общий локальный timeout требует отдельного решения,
если этот монолитный запуск нужен регулярно.

## Повтор R6 на демо, 28 ноября 2026

R6 остановлена по member deadline: **114 выполненных из 120**, из них
110 scored (54 succeeded, 56 failed), четыре отменены с подтверждённым release,
шесть не запускались. End-to-end pass: **26/120**. Все четыре native verdicts
остаются **inconclusive**. Исходные выбранные assessments сохранены.
[Все 120 исходов, native views, расходы и ограничения](../../tasks/evidence/v417-010-results-r6-demo-20261128.json).

Серия исполнялась на существующем демо: Server `cfe6a7217`, Runtime
`893f78667`, ADK 2.15.0, OpenRouter concurrency **4**, три фиксированных класса,
пять повторов. Debug `facts-ab-debug`: исходный OTLP сохранён и передан в Phoenix.
Модель и пороги сохранены; отдельного стенда нет.
[Freeze до dispatch](../../tasks/evidence/v417-010-freeze-r6-demo-20261128.json).

| Сравнение | Выполнено / scored | Succeeded, первая / вторая сторона | End-to-end pass, первая / вторая | Native verdict |
| --- | ---: | ---: | ---: | --- |
| Terminal reasoning off/on | 30 / 30 | 0/15 · 2/15 | 0/15 · 1/15 | inconclusive |
| Compactor reasoning off/on | 30 / 30 | 14/15 · 12/15 | 11/15 · 7/15 | inconclusive |
| Terminal off/handoff | 30 / 30 | 0/15 · 9/15 | 0/15 · 7/15 | inconclusive |
| Controlled compact/masking | 24 / 20 | 12/15 · 5/15 | 0/15 · 0/15 | inconclusive |

Последнее сравнение содержит 14 controlled и 10 masking запусков; четыре
отменённых участника не получили assessment. Denominator каждой стороны остаётся
15. Off/on в первых двух сравнениях переключает `includeReasoning`; обычного
`context management=none` baseline в R6 нет.

[Terminal](../../tasks/evidence/v417-010-r6-terminal-observation-20261128.json):
28 `worker_summarized` без обязательного result.
[Compactor](../../tasks/evidence/v417-010-r6-compactor-observation-20261128.json):
checkpoint применён в 26/30, успешное действие после него подтверждено в 21/30.
Среди отказов — `empty_output`, context limit и OpenAPI `apiKey` с `in: path`.
Применение checkpoint, продолжение и валидность результата — отдельные проверки.
[Handoff](../../tasks/evidence/v417-010-r6-handoff-observation-20261128.json)
повысил наблюдаемый pass до 7/15, сохранив шесть ошибок исполнения. Это не
доказательство выбора defaults. Первые три сравнения имеют по 15 полных token
пар; описательные интервалы в evidence условны на трёх fixtures и не заменяют
native exclusions/gates.

[Первый handoff](../../tasks/evidence/v417-010-r6-first-handoff-usage-20261128.json)
содержит **44378 tokens / 12 calls, complete**: прямые 8176 + 29824 и summarizer
6378 ровно один раз; model-free executor явно сообщил нули. Однако четыре
поздние отмены раскрыли другой класс accounting-дефекта: три отчёта сохранили
183603, 43631 и 47126 известных токенов, при этом direct phase сообщает ещё
один вызов без usage. Normalizer@4 ошибочно назвал эти subtotal complete.
Исправление V500-011 сохраняет числа и меняет coverage на partial под новой
immutable версией normalizer@5; история R6 не переписывается. У потерянного
Runtime Worker report отсутствует. **7586097 известных токенов и USD1.2160388392**
— нижние наблюдаемые суммы, не полный расход серии. Cache usage unavailable.
Token/cost интервал для последнего сравнения не публикуется.

OTLP присутствует для всех 114 Runs (2744 unique spans), полный доступный
Worker/Planner coverage проверен для **113/114**; collector gaps и ошибки
forwarding не обнаружены. Для 23 auditable controls 22 имеют подтверждённую
активацию вопроса. Запись SDK callback описывает собранный запрос, не транспортные
байты Gateway. В поздних вопросах R6 не была объявлена точная ожидаемая форма
объекта; строковые ответы нельзя трактовать как доказанную потерю памяти.
V500-009 вводит отдельные format/content/activation checks и новую контрольную
пару R7 с прежними фактическими значениями.

Потерянный source-review/masking Run на cloudru2 имеет единственную запись
сборки SDK-запроса в 17:41:44 UTC. Через 20 минут member deadline отменил Run;
joined cleanup завершился TimeoutError в 18:01:51 и Runtime корректно fenced с
кодом70. Последняя запись не доказывает отправку inference; точный ожидающий
owner в сохранённом journal не виден. Worker attempt timeout — 900s, абсолютный
Stage deadline — 1800s, member — 1200s; recovery ожидание и joined cleanup имеют
отдельные границы. V500-012 добавляет безопасные correlation/phase/task-frame
события перед fencing, сохраняя timeout/join semantics. В R7 внешний member
budget должен покрывать Stage deadline и cleanup.

[Дополнительный read-only разбор Gateway](../../tasks/evidence/v417-010-r6-gateway-forensics-20261128.json)
нашёл 311 terminal requests за соответствующее окно: все успешны, максимальная
длительность97.236s, параллельный Gateway обслуживал запросы. Но Run/trace ID не
связывается с этими rows; единственный временной кандидат86.308s остаётся
**неатрибутированным**. Terminal-only журнал не исключает pending call без
завершённой записи. Исторического20-минутного heartbeat/recovery timeline после
release нет. Эти данные не устанавливают точный ожидающий owner.

После release восстановлены ordinary entrypoints всех четырёх существующих
Runtime; очередь открыта, allocations0, агенты idle. Данные Projects/Evals,
модель, collector и Phoenix сохранены. Промежуточные выводы не обосновывают смену
reasoning defaults или модели. Следующие проверки — корректная late-format
пара, обязательный output после summarized continuation и существующая domain
validation с bounded repair/retry на настоящем source workspace.

## Историческая серия R5

28 ноября 2026 года R5 остановлена с **63 выполненными из 120 запланированных
участников**: 31 Run succeeded, 32 failed; 62 native assessments — fail,
один выполненный участник unscored, ещё 57 не запускались. Все четыре native
сравнения остаются **inconclusive**. Полной повторной проверки handoff/masking
нет; V417-010 не закрыта. Для последующего повтора были назначены исправления измерений
[V500-005](../../tasks/done/v500-005-delivered-context-observer-evidence.yml) и
[V500-006](../../tasks/done/v500-006-context-eval-output-contract.yml).
[Все 120 исходов, расходы и native summaries](../../tasks/evidence/v417-010-results-r5-20261128.json).

Это исследование показало рабочее применение compaction и несколько конкретных
проблем на границах инструментов, telemetry и evaluator. Оно пока не позволяет
выбрать `includeReasoning`, оптимальный threshold или production-пилот.
Замороженные оценки сохранены без исправления задним числом.

## Исполнение и причина остановки R5

| Сравнение | Expected | Выполнено | Succeeded / failed | Scored | Не запускалось |
| --- | ---: | ---: | ---: | ---: | ---: |
| Terminal reasoning off/on | 30 | 30 | 2 / 28 | 30 | 0 |
| Compactor reasoning off/on | 30 | 30 | 28 / 2 | 30 | 0 |
| Terminal off / terminal handoff | 30 | 3 | 1 / 2 | 2 | 27 |
| Controlled compact / masking | 30 | 0 | 0 / 0 | 0 | 30 |

Непосредственный триггер остановки consumer воспроизведён read-only:
`verify_export` требует `otlp-http@1` у каждого diagnostic report и отвергает
`planner_executor` с `adapters: []`. Два Worker report этого Run полны и
успешно flushed; Planner spans также сохранены. Успешный Run не получил
assessment из-за ошибки evaluator. Дополнительно native Eval помечает его
80 328 наблюдаемых токенов как `partial`; даже после устранения ошибки observer
это блокирует новые submissions по правилу полного cumulative usage.
Причина неполной маркировки требует разбора общего владельца accounting;
наличие токенов в spans не превращает native counter в complete.

После остановки все четыре внешних experiment закрыты через native cancellation;
уже завершённые Run не заменялись и не повторялись ради лучшей оценки.
`make eval-context-compaction-live` завершился ошибкой неполной серии
(consumer exit 1, make exit 2). Инфраструктурные и measurement-сбои остаются
отдельными от ошибок доменных ответов.

## Что можно заключить из артефактов и traces

Во всех 30 compact off/on Runs проверен исходный OTLP и native diagnostics:

- В **24/30** применена хотя бы одна compaction: по 12/15 в каждой стороне.
  Шесть небольших исполнений не создали достаточного давления на контекст.
- В **21/30** успешные tool spans начинаются после конца успешной операции
  `operation.kind=context_compaction`. Это реальное продолжение работы.
- В OTLP всех 30 отсутствует `model.phase`. Producer выставляет этот атрибут,
  но allowlist адаптера его удаляет; имя context span заменяется на
  `contractor.worker.error`. `operation.kind`, status и timestamps сохраняются.
  Замороженный observer поэтому считает продолжение нулевым во всех 30.
  V500-004 проверила emitted phase на синтетической protobuf-проекции,
  но не обнаружила потерю через настоящий adapter.
- Native diagnostics сообщает 48 compactor calls и два archive reads.
  Доступность reasoning видна в применённых checkpoints обеих сторон;
  off не включает reasoning, on включает его с отмеченным bounded truncation.
  Последний snapshot каждого Run не является полным журналом всех checkpoints.
  В первом terminal-блоке также разобраны 14/14 auxiliary inputs каждой
  стороны: tagged reasoning отсутствует во всех off и присутствует во всех on.
  В восьми on inputs reasoningTruncated=true. Это подтверждает применение
  переключателя и его лимита, а не выигрыш от него.

[Счётчики по каждому compact Run и исходная граница потери phase](../../tasks/evidence/v417-010-otlp-phase-observation-20261128.json).
Supplementary подсчёт порядка действий не заменяет frozen native quality check.
Source receipts из обычного `read_artifact` и чтение native archive — разные
измерения. HTTP/probe capability не предоставлялась; отсутствие сетевых probes
обеспечено capabilities и не доказывает решения модели.

Среди 31 опубликованного результата все 31 — синтаксически корректный JSON,
все сохраняют constraint IDs. Все 13 опубликованных OpenAPI документов
принимает pinned `kin-openapi` validator. Во всех девяти опубликованных source
reviews проекция finding на path/line/kind совпадает с независимо разобранным
AST; точная структура finding совпадает только в пяти. Эти частичные проверки
не повышают native quality assessments до pass.

Общий `well_formed_evidence=false` часто описывает несовпадение контракта, а не
невалидный JSON или потерю сведений. Scorer напрямую требует `responses[200]`
для каждой операции и operation-level security, хотя видимое задание допускает
стандартные альтернативы. Offline замена только POST200 на POST201 или перенос
той же tenant security на уровень документа ломает scorer при сохранении
валидности OpenAPI. В live-артефактах шесть документов используют 201, два имеют
LikeC4 как list вместо ожидаемой строки. В negative-memory видимое «observed
fact IDs» не уточняет probe IDs против receipt IDs и состав набора; все девять
опубликованных ответов расходятся с точным expected observed set. Этот fail
нельзя целиком приписывать compaction.
[Независимые counterexamples](../../tasks/evidence/v417-010-scorer-contract-counterexamples-20261128.json).

Из failed attempts сохранены `worker_summarized`, `worker_summarization_failed`,
`worker_output_limit_exceeded` и `worker_compaction_failed`. Успех lifecycle
Run и успех полного quality gate учитываются отдельно. У terminal off/on
28 из 30 Run не дошли до обычного опубликованного результата; по этой серии
нельзя оценить самостоятельную полезность текста terminal summary.

## Наблюдаемые расходы и неопределённость

Для **62/63** выполненных участников полны **3 370 127 токенов**. Ещё у одного
наблюдаемы 80 328 токенов с native coverage `partial`: это не полный итог.
Для всех 63 полны counters: **495 model calls, 528 tool calls, 121 tool failure**;
native стоимость всех 63 — **USD 0.5732791227 reported**. Cached-input counters
не доступны как полная сравнимая метрика. Cost per quality-passed result
не определена: подтверждённых полных quality passes нет.

| Role | Calls | Tokens в Runtime phase breakdown | USD reported |
| --- | ---: | ---: | ---: |
| Worker main | 380 | 2 385 844 | 0.3551507646 |
| Compaction | 48 | 627 676 | 0.1367655726 |
| Finalization | 30 | 56 591 | 0.0138111793 |
| Terminal summary | 32 | 364 154 | 0.0655014092 |
| Planner handoff | 5 | phase total недоступен; spans содержат 16 190 | 0.0020501970 |

Role costs и Runtime phases — breakdowns, их не прибавляют повторно к cumulative
Eval usage. Родительские Audit и дочерние Run расходы также не суммируются.
Цена может иметь complete coverage при partial token counter.

В двух полностью выполненных блоках native metric cohorts включают все 15 пар,
в том числе execution failures:

| Сравнение | Tokens off / on | p50 / p90 tokens off | p50 / p90 tokens on | Ratio on/off, условный 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Terminal | 404 732 / 479 196 | 26 287 / 39 685 | 33 659 / 44 364 | 1.184 [1.011; 1.394] |
| Compactor | 1 011 437 / 1 418 003 | 65 994 / 99 572 | 92 986 / 149 717 | 1.402 [1.067; 1.802] |

Native duration p50/p90: terminal off 82.2/101.6 с, on 71.3/210.9 с;
compact off 141.3/179.5 с, on 177.4/285.5 с. Ratio суммарной duration:
terminal 1.514 [0.996; 2.106], compact 1.360 [1.065; 1.677].
Intervals — supplementary percentile bootstrap из 10 000 resamples существующих
native pair deltas, seed417. Они условны для этих трёх синтетических кейсов и
их повторов, не отражают неопределённость на новых задачах и не создают нового
comparison verdict. Пары — независимые end-to-end Run, не replay одинакового
checkpoint. Первые блоки частично выполнялись одновременно с Facts на общем
Gateway; duration не является изолированным performance benchmark.

В этих блоках on расходует больше токенов, но валидного подтверждения качества
недостаточно. Terminal и compactor рассматриваются отдельно: выбирать off/on
или оптимальные параметры по этим данным преждевременно. Handoff и masking
не имеют достаточных повторов для сравнительного вывода.

## Заморозка, воспроизводимость и следующие шаги

Все четыре R5 сравнения прошли native source/task preflight до первого dispatch:
120 expected members, три кейса, пять повторов на сторону, seed417,
concurrency1, 20 минут на участника и 24 часа на consumer. Все прочие finite
call/token/tool ceilings сохранены в manifest. Модель осталась настроенной
`glm-5.3-flash`, upstream `openrouter/z-ai/glm-5.3-flash`; четыре фактических
Worker/Planner/summary/compactor alias принадлежат общему frozen policy set.
Физическая ревизия весов недоступна.

Runtime: Python3.13.16, ADK2.15.0, lock
`sha256:e644f2f9bac0d9eac615deb2a425da4214781795253bc20af05e847efa3197ee`,
build `sha256:01d5753d7daf3184358a0ef393114ec292c2f6f6f9845894376499c972c9c88a`.
Server source — `d4b8c5112fef383a47ce3aae9abc1094e346c2e5`.
Policy clones сохраняют текущие configured sampling/aliases; это другая
заморозка, чем ноябрьские ограниченные policies старых попыток. Template4,
Workflow1; ratio0.006 при context1M даёт soft6000, keepRecentGroups1,
maxCompactions4. Эти значения не объявляются оптимальными.
[Полная заморозка](../../tasks/evidence/v417-010-freeze-r5-20261128.json).

Перед вторым блоком исправлен observer по emitted phase. Read-only replay
обоих observers совпал на всех 30 прежних terminal Run; execution IDs и ранее
выбранные records сохранены. Resume использовал прежние native plans и
submission keys, без повторных model calls. Первоначальный R5 consumer snapshot
с 30 завершёнными и 90 незапущенными — пересекающийся snapshot той же серии,
не дополнительная выборка. Последующий реальный export выявил описанное выше
ограничение этого исправления.
[Observer bridge](../../tasks/evidence/v417-010-observer-phase-r5-20261128.json).

Предложения по следующему шагу:

1. V500-005: проверить evaluator через реальный OTLP adapter, разделить контракты
   Worker/Planner и сохранить fail-closed при неполном native usage. Отдельно
   выяснить partial token coverage handoff; не подменять его суммой spans.
2. V500-006: объявить точный видимый output schema и независимые domain checks;
   различать JSON/schema/данные/continuation. Подтвердить исправление offline
   на контрпримерах до новой заморозки.
3. После этих prerequisites подготовить новую frozen серию. Старые identities,
   truth, scores и расходы сохранить. Выбор includeReasoning, threshold и
   production-пилота оставить открытым до валидного сравнения.

R1–R4 остаются отдельными неполными попытками. R4 от 28 ноября: два failed,
один cancelled, 117 unsubmitted из 120. Её collector отвергал допустимые
external Run IDs; проверка формата исправлена, R5 получила новые identities.
Все три R4 Run released; первоначальный consumer timeout и последующий native
cancellation сохранены отдельно.
[Evidence R4](../../tasks/evidence/v417-010-protocol-attempt4-20261128.json).

`debug` был выбран до dispatch. Для всех 63 R5 Run сохранено 1 276 исходных
spans, digests начальной redacted OTLP-проекции контекста и точные native outputs/diagnostics/costs.
Digests вычислены по сохранённым model alias/phase и GenAI input messages,
system instructions и tool definitions первого Worker span. Они меняются
вместе с Run/revision IDs; это не raw provider bytes, не controlled SDK
projection после callback и не доказательство одинакового checkpoint.
Controlled later-question/masking adapter в R5 не исполнялся. Truth, вопросы,
ответы и reasoning остаются вне публичного отчёта и model workspaces.

Собственные процессы joined; все 103 Run общего стенда released. PostgreSQL
custom archive восстановлен в проверочную базу: совпали counts и sorted row
digests всех 61 таблицы и состояния sequences. Обе базы и собственный cluster
удалены, временные ключи/PKI/workspaces удалены. Demo и общие secrets не менялись.
Существующий Phoenix оставлен работающим; 200 сохранённых packets / 1 867 spans
общего стенда получили подтверждение доставки.
[Общий cleanup](../../tasks/evidence/v500-002-shared-cleanup-20261128.json).

Offline fixture gate прошёл: 45 Python cases, 105 recorded samples и два Go
package suites. Эти проверки не доказывают пригодность live observer: найденные
разрывы export-границы сохранены как отдельные дефекты. `make lint` прошёл полностью; после финального bookkeeping также прошла
проверка task records/BACKLOG. Полный release gate не запускался.

## Исторический отчёт на 16 ноября 2026

Ниже сохранены исходы и ограничения прежних попыток. Указание о паузе относится
к состоянию на 16 ноября и отменено новым запросом пользователя.


V417-009 и V466-021 приняты; V417-010 не завершена и по указанию пользователя
приостановлена до команды продолжить. R3 подтверждает source/task pins во всех
60 парах; после трёх Runs новые submissions остановлены. Сетевой выход Gateway
восстановлен 16 ноября 2026 года. Обнаруженная в попытке2 недостающая provenance
external Eval исправлена в V466-021. Модель, gates, truth и параметры не
подгонялись по held-out результатам. Рекомендаций по reasoning, оптимальному
threshold или включению пилота нет.

## Что реально выполнено

| Попытка | Замороженный denominator | Завершено | Отменено | Не запускалось | Native quality assessments |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1: ошибка isolated observer | 120 | 1 | 0 | 119 | 0 |
| 2: отсутствуют native source/task pins | 120 | 36 | 1 | 83 | 36 |
| 3: пауза по команде пользователя | 120 | 3 | 0 | 117 | 3 |

Попытки имеют разные frozen identities и не смешиваются в одну выборку.
R3 заморожена на чистом `e6268ad21` после V466-021, без изменения модели,
задач, критериев или параметров. Все 60 пар прошли проверку pins до первой
submission. Три Run завершились ошибкой естественным образом; оценки — fail,
известны 123 541 токен и USD 0.0239856091 reported. Текущий Run дождались,
не отменяя; остальные 117 участников не запускались. Эта пауза не даёт
результата повторного сравнения. Временный ключ отозван, процессы joined,
база удалена после сохранения точных native exports и частного PostgreSQL
архива. Продолжение требует команды пользователя и проверки frozen clocks
и credentials; старые исходы сохраняются.
[Заморозка R3](../../tasks/evidence/v417-010-freeze-r3-20261116.json),
[пауза и расходы](../../tasks/evidence/v417-010-protocol-paused-r3-20261116.json).

Первая остановилась до assessment: `python -I -S` исключает каталог скрипта
из `sys.path`, поэтому observer не импортировал соседний client. Исправление
явно загружает pinned sibling через `importlib.util`. Тест через настоящий
изолированный subprocess воспроизводит ошибку до исправления и проходит после;
тот же сохранённый Run проверен без нового вызова модели.
[Данные попытки1](../../tasks/evidence/v417-010-protocol-attempt1-20261116.json).

Во второй попытке все 30 terminal off/on запусков завершены и оценены.
Compact off/on имеет шесть завершённых запусков и один отменённый. Handoff и
контролируемое compact/masking сравнение в held-out серии не запускались.
Всего 13 Runs succeeded, 23 failed, один cancelled. Все 36 опубликованных
quality assessments — fail; это не подменяет неизвестные исходы остальных
84 членов. Из ошибок выполнения 22 имеют `worker_summarized`, одна —
`worker_summarization_failed`.

Для 36 членов известны **1 377 320 токенов** и **USD 0.1930442420 reported**.
У отменённого члена полные usage и цена недоступны. Это известная часть
расхода, не полный итог и не нулевая цена отменённого вызова. В первой попытке
отдельно сохранён расход USD0.0048948605. Все failed/cancelled/unrun члены
остаются в своих denominator.
[Данные попытки2](../../tasks/evidence/v417-010-protocol-attempt2-20261116.json).

## Почему native сравнение не состоялось

`resolveExternal` сохраняет локальные executable snapshots и observed pins
конфигурации. `source/tasks` добавляются native plan builder, но не external
registration. Существующий `verifiedComparisonPins` поэтому правильно
отказывает в сравнении required-equal dimensions. Все 60 native пар попытки2
помечены `pins-unverified`; итог каждого сравнения остаётся `inconclusive`.
Operator-pinned входы и конфигурация в manifest не превращают producer claims
в observed provenance сервера (EVM-R31, EVM-R135, EVM-R138).

Preflight V417-010 ошибочно разрешал такой план. Теперь consumer читает
штатные pair exclusions до первой submission и отклоняет `pins-unverified`.
Регрессия до исправления допускает запись submission, после — не делает
ни одной записи. Read-only replay сохранённого native плана отклонён после
19 GET, без model calls, results или assessments.

Численные paired intervals и сравнительный token ratio здесь не публикуются:
native пары исключены, и отдельный локальный comparison engine не обходит
это решение. Даже при полной серии её gates не могли бы дать рекомендацию.
По решению пользователя общий владелец Eval исправлен в **V466-021**:
новые bindings наблюдают проверенные локальные inputs/effective tasks по
общему с native plan builder правилу. PostgreSQL, API, wire и lint проверки
прошли. Старые immutable registrations не переписываются; последующая серия
потребует новой заморозки с сохранением связи с обеими неполными попытками.

## Зафиксированный протокол

| Сравнение | Варианты | Запланировано на попытку |
| --- | --- | ---: |
| Terminal reasoning | off / on | 30 |
| Compactor reasoning | off / on | 30 |
| Terminal continuation | terminal off / terminal → streamline | 30 |
| Контролируемое продолжение | native compact / observation masking | 30 |

Три класса: Python source review; контракт 12 API routes и dependency
projection; negative-result memory из 48 наблюдений. По пять повторов на
каждую сторону. Terminal off в двух сравнениях — независимые члены.

Попытка2 зафиксирована до первого dispatch: manifest
`sha256:5cfcf096990838527eafbe9106c200609491c0a7cd2ac34951c90977f6207c8f`,
seed417 только для порядка, concurrency1, 20 минут на члена, 24 часа на
consumer. Gates: candidate pass1, quality drop0, total-token ratio1.
[Точные pins и attestation](../../tasks/evidence/v417-010-freeze-r2-20261116.json).

Настроенная модель — `glm-5.3-flash`, upstream
`openrouter/z-ai/glm-5.3-flash`. Alias Worker, Planner и summarizer сохранены
из конфигурации `cc78cc13596ab7d7`; физическая ревизия весов недоступна.
Один существующий auxiliary alias обслуживает summarizer и compactor.
Клонированные ограниченные политики сохраняют alias, context/output caps и
температуру0.6. Runtime — Python3.13.16, ADK2.13.0, lock
`sha256:945f997f38cabe445f1f05a559a26089fdf3bf44c95b523a6d8eb71c8e235c65`;
build чистого `1f80459f36dad3901fb61d4bf612bf52852b7808`.

Общие параметры: ratio0.006 при configured context1M (soft6000),
keepRecentGroups1, maxCompactions4; template version4, неизменная общая
методологическая инструкция. Live-копия фиксирует выбранные policies/Gateway
и summarizer cumulativeBudget200000 при caller maxTotalTokens250000.
Это исследуемая конфигурация, не production-рекомендация и не оптимум.

Totals принадлежат native cumulative Eval usage. Runtime phases и monetary
activity — breakdowns, не дополнительные затраты. Byte compression не
пересчитывается в токены. SDK digests — redacted request projections, не
raw provider transport; fresh Run/revision IDs отличаются. Идентичный replay
native checkpoint не поддерживается. Пары case/repetition не означают
одинаковое состояние Runtime.

## Development и ограниченные наблюдения

До held-out выполнялись отдельные development fixtures. Soft12000 сработал
после полезных инструментов: prompt12744 →3066, но дальнейшей полезной работы
не было. При soft6000 development03 имел три успешных инструмента после
checkpoint и prompt6928 →2522. Оба development-контроля реально активировались
и верно ответили на поздний вопрос; дальнейших инструментов было пять после
native compact и16 после masking. AST подтверждал identity sink, однако
schema/hypothesis-ID промахи сохранены. Эти одиночные прогоны не доказывают
улучшения. [Development02](../../tasks/evidence/v417-010-development-20261116-02.json),
[development03 и контроли](../../tasks/evidence/v417-010-development-20261116-03.json).

В попытке2 первый compact-off source Run применил checkpoint1:
prompt6646 →2233; main33658, compaction6386, finalization1020 токенов.
Уменьшение одного prompt не является экономией полной задачи. Незавершённой
серии недостаточно для выбора includeReasoning, threshold, keepRecentGroups,
maxCompactions или пилота. Terminal arms оценивают end-to-end завершение,
а не самостоятельную полезность текста terminal summary.

Observer различает валидную пагинацию text-artifact (`truncated=true`) и
native telemetry envelope `{truncated,preview}`. Последний делает evidence
недоступным на arguments и output. Проверки используют настоящий content
encoder и protobuf projection. Успешные post-checkpoint tool spans,
source receipts и native archive reads — разные измерения. HTTP probes
capabilities не допускают; их отсутствие не доказывает решения модели.

## Инфраструктура и границы

Первый отдельный development Run15 ноября остановился на DNS/WireGuard
Gateway failure: девять физических попыток, неизвестные tokens, estimated
USD0. Его исходы не скрыты.
[Development15](../../tasks/evidence/v417-010-development-20261115.json).

По указанию пользователя16 ноября Gateway переведён на выделенный peer
существующего VPN-узла. Прежний peer, Gateway identity и mesh сохранены;
deployed и защищённые локальные profile/metadata обновлены с rollback backups.
DNS, readiness, provider HTTPS200 и native fail-closed check проходят.
Настроенная модель не заменена. Persistent recovery не является disposable
ресурсом исследования.

Hidden truth, вопросы до activation, raw answers и reasoning остаются вне
model-visible inputs/workspaces и публичного отчёта. Credentials не
публикуются. Обе попытки отменены через native lifecycle, собственные ключи
отозваны, процессы joined и owned disposable database удалена после экспорта.
623 evaluator-private файла (16 275 048 байт) сохранены в ignored
`.local/v417-010-private-evidence-20261116`; ephemeral auth/cipher keys, PKI
и workspaces удалены. V417-004 остаётся зарезервированной in_progress и выполняется LAST.

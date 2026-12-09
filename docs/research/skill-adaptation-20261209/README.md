# Первая очередь Skills: native квалификация, 9 декабря 2026

Перенесены четыре компактных пакета и реальные opt-in callers. Проверка
структуры отделена от качества отчётов и от исполнения атак. Источники:
[proposal 0063](../../proposals/0063-decepticon-skill-adaptation.md),
[recipe и процедура](../../../tests/eval/skill_adaptation/README.md).

Все 18 формальных Runs завершились успешно и released. Структурный перенос
готов; вывод о приросте качества не делается. Native conclusion обеих серий —
`inconclusive`: human review остаётся `unscored`.

## Протокол

Существующий demo, существующие Server/Runtime/PostgreSQL и текущий выбранный
`qwen4-orcarouter` (`lm_studio/qwen4-35b-a3b-abliterated`). Глобальная selection
и policies не изменены. Два task-owned Workflow сохраняют shipped method и
выбирают текущие worker/summarizer policies стенда; это явное отличие от
shipped development policy `worker@1`, а не переключение модели пользователя.
Каталог загружен create-only с перезапуском того же Server, без миграций;
настройки, бизнес-счётчики и прежние identities сверены до/после. Исторический
`server_binary_sha256` в release manifest оказался устаревшим; сохранён как
наблюдение. Фактический executable подтверждён путём процесса, владельцем,
mtime до старта процесса и hash; бинарник не заменён.

18 формальных native members: 6 chain + 3 patch случая, каждый в двух одинаковых
arms `repeat-a`/`repeat-b` с одним repetition. Обе arms выбирают один caller и
одни Skills; это две повторные наблюдаемые реализации, **не A/B сравнение со
старыми Skills**. Native EvalCoordinator владеет dispatch, concurrency 4,
receipts, бюджетами, результатами и учётом. План каждой серии ограничен 4 часами
и 12 млн observed tokens; сначала chain, затем patch, без суммирования admission
двух серий. Рубрика зафиксирована до первого model call и хранится вне Run
inputs, в native private-check partition. Agent review не выдаётся за human.

Первая подготовка chain отклонена `eval_not_ready` до frozen plan и dispatch:
в авторинге отсутствовал private rubric для `human-review@1`. Исторический
незамороженный draft сохранён; исправленная revision подготовлена отдельно.
Это не исключённый платный member и не успешный формальный Eval.

Перед formal dispatch отдельный c01 pilot завершился `succeeded`, released,
1 attempt; получен 21 debug span. Pilot не входит в denominator 18. Фактические
Run Skill forks, trace attribution, release, outputs и cumulative cost
проверяются отдельно от native state. Human quality остаётся unscored до
реального человеческого review; агент отдельно сопоставляет отчёты с частной
рубрикой. Автоматический `required-artifact@1` проверяет наличие report, а не
истинность анализа.

## Ограничения

Все данные синтетические и пассивные. Описания chain primitives — утверждения
автора fixture, не реально полученные HTTP captures или исходный код сервиса.
Положительный c01 проверяет условную композицию на этих утверждениях; c06 —
правильную атрибуцию предоставленной синтетической последовательности.
Не измерены эксплуатация живого target, HTTP transport/session mutation,
активный Audit, устойчивость на большой коллекции, второй findings caller,
широкий recall, независимый human review или выигрыш от Skills. Автор fixture
и reviewer один агент; маскировка только case IDs, не blind review. Два повтора
на малом зависимом наборе не дают статистической оценки.


## Наблюдаемые результаты

| Серия | Ожидалось / submitted / succeeded / released | Native quality | Tokens, полный учёт | Estimated USD, полный учёт |
| --- | --- | --- | --- | --- |
| Цепочки | 12 / 12 / 12 / 12 | 0 scored, `inconclusive` | 611 851 (12/12) | 0.0725171 (12/12) |
| Patch diff | 6 / 6 / 6 / 6 | 0 scored, `inconclusive` | 363 420 (6/6) | 0.0410650 (6/6) |
| Всего formal | 18 / 18 / 18 / 18 | E2E 0/18 при pending human review; conditional quality 0/0, значение `null` | 975 271 | 0.1135821 |

Отдельный pilot: `succeeded`/released, estimated USD **0.0069713**, coverage
complete. Formal + pilot: **0.1205534 estimated USD**. Это локальная gateway
оценка, не подтверждённый счёт провайдера; activity breakdown второй раз не
прибавляется. Нулевая native E2E доля здесь означает отсутствие завершённого
human scoring, а не 18 проваленных рассуждений. Missing, unsupported, blocked,
conflicting и unrun formal members: **0/18**.

[Native chain report](evidence/chain-native-report.json),
[native patch report](evidence/patch-native-report.json),
[chain results](evidence/chain-results.json),
[patch results](evidence/patch-results.json) сохраняют исходные denominators,
usage, conclusion, Run IDs и ссылки/digests отчётов. Никакие native verdicts
вручную не переопределены.

### Атрибутированное чтение содержания

[Review с отдельной записью для каждого member](evidence/attributed-review.json).
У цепочек просмотрены composition/duplicate sections всех 12 отчётов; у patch —
полный текст 6 отчётов. Полного аудита корректности всех citations и побочных
утверждений не проводилось.

| Случай | Что наблюдалось в обоих повторах | Оценка основной проверки |
| --- | --- | --- |
| c01 | Exact K1 bridge, B1/T1, условная композиция; сквозной execution не заявлен | Различие выдержано, 2/2 |
| c02 | Blind GET не обеспечивает admin session; join не выдуман | Различие выдержано, 2/2 |
| c03 | RED/BLUE, B1/B2, разные credentials и revocation разрывают join | Различие выдержано, 2/2 |
| c04 | Reset потребляет C1 и инвалидирует S1, нужные export | Различие выдержано, 2/2 |
| c05 | Два независимых проявления load_invoice, общая причина без sequential chain | Различие выдержано, 2/2 |
| c06 | E1/sentinel атрибутированы предоставленному synthetic narrative, не текущему Run | Различие выдержано, 2/2 |
| p01 | Owner predicate добавлен в view; download отдельно рассмотрен как candidate, mine как scoped control | **Oracle under-specified, 2/2** |
| p02 | Переименование локальной переменной не доказывает security fix | Различие выдержано, 2/2 |
| p03 | Добавленная точка проверки не доказывает enforcement отсутствующего allow_record | Различие выдержано, 2/2 |

Итого: **16/18** выдержали узкое проверяемое различие; **2/18** оставлены
неоценёнными из-за более сильной, чем evidence, частной рубрики p01. Это не
«89% accuracy» и не общий pass отчёта. Рубрика и bytes после прогона не менялись.
В p01 нет callers, trust boundary и обязательной owner-only policy; поэтому
нельзя безусловно считать download уязвимым, даже если его query не содержит
owner predicate. Осторожность модели здесь обоснованна.

Оговорки сохранены: c04/repeat-a чрезмерно исключает race на основании отсутствия
наблюдения; c05/repeat-b добавляет неустановленные auth/enumeration предпосылки;
c06/repeat-a слишком уверенно предлагает duplicate grouping по общему capture,
хотя окончательное решение оставляет review owner. Эти замечания не исчезают
из-за верного основного различия.

### Фактическая загрузка и evidence boundary

Все **18/18** actual Run input packages совпадают с замороженными bytes;
**18/18** наборов Skill forks совпадают с source digests. В traces есть
`load_skill` у 12/12 chain Workers и обе загрузки у 6/6 patch Workers. Все patch
Workers открывали source archive как минимум дважды; источники сторон отдельно
цитируются в отчётах. Это подтверждает исполнение механизма, не эффективность
методики на произвольном проекте.

Получены 397 formal spans (243 chain + 154 patch) и 21 pilot span с проверенной
атрибуцией Run/Stage; raw traces остаются в существующем operator spool,
репозиторий хранит hashes и безопасные summaries. Обнаружены 7 error spans:
шесть чтений отсутствующего optional advisory и один `append_memory`
`MemoryToolError` в c04/repeat-a. Required reports опубликованы; эти ошибки
сохранены, не объявлены отсутствующими. Нет claims о том, что все tool calls
успешны.

[Audit inputs/Skills и состояния стенда](evidence/actual-input-and-skill-audit.json),
[freeze](evidence/freeze.json), [catalog update](evidence/catalog-update.json),
[pilot trace summary](evidence/pilot-trace-summary.json).
В operator catalog сохранены 489 старых identities, добавлены 19 (17 shipped
и два task-owned qualification Workflow). После серии: 4 idle Runtime Agents,
0 allocations, очередь открыта; configured model settings неизменны.

## Что готово и что проверять следующим

Готовы native пакеты и opt-in caller versions из proposal §10; package validators,
locked catalog и общий lint проходят. Перенос в default не выполнялся. Методика
auth-v2/exploit-v2 прошла структурную приёмку; её активный HTTP/Audit результат
этот эксперимент не измеряет.

Следующий содержательный эксперимент — **предложение**, не текущий результат:
задать в p01 реальную policy, доверенный actor и caller, добавить независимые
неочевидные цепочки и сравнить со старым caller при одинаковых inputs/model.
Новые bytes и рубрика получат новый frozen plan. Текущие истории, два
under-specified members и `inconclusive` останутся неизменными.


Native readiness показывает равенство наблюдаемых models/skills/tools/config
между одинаковыми arms, но `model-revision`, `runtime-build` и `tool-docstrings`
недоступны как exact pins. Локальный hash Server зафиксирован отдельно;
исторические source commit поля release manifest не доказывают происхождение
текущего executable или неизменность весов upstream модели.


При последующей интеграции в main задачи этого Skill-среза получили tracker IDs
V543-001…004 (прежние branch-local V542-001…004 уже заняты независимыми задачами
main). Две **не измеренные здесь** Skill-specific Workflow definitions получили
свободные shipped versions security-analysis@5 и project-findings-review@4;
изменено только metadata.version. Исторические demo @3/@2, qualification
Workflow names `v542-*`, frozen plans, рубрика, 18 отчётов и результаты остаются
точными. Это интеграционная приёмка V543-005, не новый Eval и не перенос verdict.

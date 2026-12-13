# Повтор длинного source cycle:24KiB summary и одна size repair

Дата:2026-12-12. [V547-007](../../tasks/v547-007-summary-repair-long-cycle-repeat.yml).
**Завершено:8/8 исходных позиций,167 released Runs,52 413 256 native tokens.**
Старт00:28:44МСК, последняя позиция завершилась05:49:39МСК12декабря.
Все167received/native trace inventories согласованы; выборочных замен нет.
Нативные Audit/member succeeded сохраняются отдельно от ошибок дочерних Runs.
[Полные финальные знаменатели и фазы](long-source-summary24-repair-20261212/final-accounting.json).
[Снимок остановок и восстановления](long-source-summary24-repair-20261212/incident-interim.json).
[Выкладка и сохранённое продолжение](long-source-summary24-repair-20261212/continuation-repair.json).
[Запуск и live metadata](long-source-summary24-repair-20261212/execution-start.json).
Наблюдатель и receiver healthy. Runtime и Gateway сохраняют serial admission1.
 Это новый эксперимент;
[все предыдущие результаты](long-source-cycle-continuation6-20261211/final-accounting.json)
и исходная готовая crAPI пара сохранены, включая failed generators, отмены и
qualification overhead. Предыдущий native current experiment finished/current,
все6Audit/96Runs released, traces полностью сверены.

## Результат по выбранному критерию объёма исследования

User2026-12-12 считает большее число проверок преимуществом и просит
задокументировать результаты. По этому критерию candidate выигрывает:
**64принятые проверки против42(+52,4%)**. Это принятые checker conclusions,
а не число независимых уязвимостей или проверенная уникальность гипотез.
Новая оценка точной корректности/полезных семейств для этой серии ещё не проведена.

| Показатель, по4исходных позиции | Control | Candidate |
| --- | ---: | ---: |
| Принятые проверки | 42 | **64** |
| Все Tasks/Runs, включая генераторы и ошибки | 67 | 100 |
| Все native tokens | 20 023 128 | 32 390 128 |
| Tokens / принятая проверка | 476 741 | 506 096 |
| Проверки после committed checkpoint в своём Run | 35 | 26 |
| Проверки с Task ordinal>30 | 0 | **8** |
| Сумма native member wall time | 1:31:07 | 3:49:35 |

Candidate расходует на61,8%больше tokens, на6,2%больше tokens/check.
Вся серия укладывается в исходные128M/12h; фактический расход arms различается
из-за выбранного пути и ранних остановок. Wall включает suspend model host и
операционную паузу, поэтому его нельзя приравнивать к времени вычисления GPU.
Календарное время серии5:20:55; qualification3 976 911tokens остаётся отдельной.
Native token completeness сохранена; один не вернувшийся запрос до recovery
имеет неизвестный usage поверх доступного native учёта, а не нулевую стоимость.

| Сопоставимая позиция | Control checks /tokens | Candidate checks /tokens |
| --- | ---: | ---: |
| crAPI repeat1 | 2 /1 115 522 | 2 /1 228 338 |
| VaultPay repeat1 | 14 /6 272 225 | **28 /14 529 982** |
| VaultPay repeat2 | 16 /7 184 284 | **20 /9 332 911** |
| crAPI repeat2 | 10 /5 451 097 | **14 /7 298 897** |

Первую пару нельзя выдавать за чистое сравнение исправленного intake: у control
сохранён `prepared-work-invalid`, candidate получил Gateway recovery и последующий
output-limit failure. В остальных трёх парах обе arms используют одинаковое
Server-only исправление V547-008. Их дополнительный описательный срез:
40vs62checks,18 907 606vs31 161 790tokens. Основной знаменатель остаётся все8позиций.

## Длинные циклы и оставшиеся границы

Всего204committed checkpoints;61принятая проверка имела committed checkpoint
до успешного result submission в своём Run. В предыдущем полном сравнении
были40vs46checks и0checks с ordinal>30. Теперь candidate/VaultPay repeat1
достиг43Tasks/28checks, из которых8 имеют ordinal>30; maximum check ordinal42.
Это продолжительность общего Audit, а не число checkpoint одного Worker.
Рост количества проверок candidate не означает большего количества его проверок
после compaction: последнее равно26vs35 и зависит от выбранных путей/размера контекста.

Пять финальных генераторов закончились `worker_compaction_failed` с причиной
**ineffective**. Прежних final `summary_too_large` в этой серии нет. Двухвызовных
compactions/живых size repairs0: ветка дополнительной попытки остаётся доказанной
детерминированными тестами, но не этой модельной экспозицией. Control/VaultPay
repeat2 закончил без технической ошибки пакетом4гипотезы/0новых проверок: это
валидная hypotheses-only публикация, а не четыре проверенных вывода. Две оставшиеся
остановки — сохранённый intake gap и отдельный `worker_output_limit_exceeded`.
Повышение24KiB/guidance/repair и изменённый intake не изолированы друг от друга;
это описательный результат текущего полного пакета, без статистического превосходства.

По приоритету пользователя сохраняем достигнутый прирост исследованного объёма.
Следующие вопросы: точная корректность и уникальность дополнительных выводов;
состав обязательного/сохраняемого контекста при ineffective; отдельная абляция
checker/generator/context handoff. [Отдельная короткая квалификация JSON correction](proposal-json-repair-20261212.md)
прошла: два новых сценария, 4/4 успешных released Run, 327 121 токен. Она
не повторяет ни одной готовой позиции и не проверяет long-cycle качество.

## Что фактически отличает candidate

Это тот же цикл и две те же роли: generator→до2гипотез→отдельные checker Runs→
результаты→следующий generator. Pinned control использует checker template5 и
generator3; candidate — checker10 и generator4. Модель, инструменты, Skills,
лимиты и compaction в этой серии одинаковы. Дополнительного critic/reviewer нет.

| Граница | Control | Candidate |
| --- | --- | --- |
| Checker scope | Одновременно просит проверить утверждение и продолжать другие релевантные области при оставшемся бюджете | Требует различающего наблюдения, завершает назначенное утверждение при достаточном основании или явном missing premise |
| Следующий шаг | Общие инструкции генерировать полезные новые гипотезы | Сначала разделить settled assertions, открытые предпосылки, technical gaps и действительно новые вопросы |
| Повтор | Общий запрет повторять отвергнутые утверждения | Требуется новый источник/условие/неразрешённое противоречие, способное изменить вывод |
| Передача оснований | Те же доступные результаты и материалы | Явно сохраняет checked revision/условия и передаёт исходный policy document, не подменяя его прежним verdict |
| Stage instructions | Полный checker contract повторяется в Stage и AgentTemplate | Краткое назначение в Stage, полный контракт в AgentTemplate один раз |

Candidate не просто сокращает Worker prompt: его файл checker instructions
14148bytes против13121, но Stage сокращён13121→310bytes. Generator instructions
расширены5733→7488bytes. Это размеры исходных файлов, не полный prompt/token count.
Сравнение всего пакета не выделяет причинный вклад каждого из трёх изменений.

Memory инструменты и хранилище одинаковы. Заметки имеют область Run/Namespace,
не инъецируются автоматически и не переживают переход к новому Run. Основная
межшаговая передача здесь — selected result artifacts и frozen context генератора.
Candidate также рекомендует прямое чтение известной заметки и одно bounded
discovery для остальных. Ни память, ни поиск в ней не стали другим механизмом.
Семантическая новизна и разумный stop остаются модельным суждением, не строгой
дедупликацией или гарантией полноты. Это уточнение зафиксировано по вопросу
пользователя12декабря; отдельная абляция пока не запускалась.

[Deployment и source proof](long-source-summary24-repair-20261212/deployment.json).
Новый release `cc543e5bfba1a1867b4a1444c8cdc2b9da20d66e` сохраняет прежний
код placement/scheduler948896 и добавляет только проверенный compaction/policy
patch21a56c69. Исполняемые изменённые файлы сверены с verified implementation;
соседний V547-004 исключён. Основная research branch при этом сохраняет его
код/evidence; release branch отдельная и не предназначена для merge в main.
Server и4Runtime обновлены на прежнем demo, business data сохранены, migrations0.
Старый trace inventory162Runs не сброшен и остаётся доступен по прежнему пути;
новый inventory544Run slots (494planned +50reserve),68GiB explicit byte budget.

Новые immutable identities: `eval_long_source_compactor_24krepair@1`,
`eval-long-source24r-{control,candidate}@1` и exact smoke closures. Новый managed
credential копирует прежние permissions и добавляет только точный новый
compactor policy ref. maxParallelRequests1, глобальный maxConcurrentRuns1,
Eval maxInFlight1. Cloud label CAS обновлён на новый immutable RuntimeConfig;
старые credentials/configs сохранены. Модель/alias, sampling, main prompts,
source snapshots,tools,Skills и60Task/60Run limits совпадают с предыдущими.

Изменение исследования — Worker hard ceiling24KiB, guidance12KiB на первом
вызове/8KiB на одном size repair, policy maxModelCalls2. Обе попытки включаются
в cumulative token budget и compaction phase. Ineffective и прочие ограничения
остаются. [Критерии квалификации](long-source-summary24-repair-20261212/qualification-protocol.json)
фиксируются до первой новой model call. Structural gate не использует ответы
для prompt tuning и не выдаёт отсутствие живого repair за его успешную проверку.

Основной повтор:8позиции (2проекта ×2повтора ×2профиля), те же128M observed
tokens и12h wall budget, отдельно от qualification и старых отменённых расходов.
Новый native protocol будет закоммичен до Start после успешной qualification.
Никаких выборочных замен или повторных попыток неудачных member. Native human
review остаётся unscored до отдельной source adjudication.

Проверки подготовки: Go catalog resolution сравнивает целиком обе closures
после нормализации только новых identities/maxModelCalls1→2; проходит.
Python research suite24tests/0skips проходит. Runtime7331passed/151declared skips,
650compaction cases, touched Go/wire/lint evidence сохранены в V547-006.

[Квалификация](long-source-summary24-repair-20261212/qualification.json):
14/14успешных released Runs,3 976 911tokens с полным phase accounting,
10committed checkpoints, received/native traces согласованы. Наблюдавшихся
двух-вызовных size repairs0: это не live proof этого branch, deterministic
V547-006 proof остаётся отдельно. Модель/alias и policy2 проверены на каждом
Run. Control и narrow прошли gate continuation с ненулевым Task/Run budget.

[Новый formal protocol](long-source-summary24-repair-20261212/protocol.json),
[preflight до Start](long-source-summary24-repair-20261212/formal-preflight.json).
Native experiment `experiment-8b107e44618dafeb802cae9117981c68`.
В нём8позиций, maxInFlight1,128 000 000observed tokens и43 200 000ms(12h),
в точности прежний полный formal allowance; qualification costs отдельны.
Старые4пары остаются в прежних identities. Новая серия исследует общий пакет
24KiB/guidance/repair и не является изолированным причинным тестом только
второй попытки. Protocol коммитится до модели, без selective replacement.

Formal Start отправлен только после protocol commit
`578ac0b4f4cd667548f914132f3298b125eaacd4` и пройденнойqualification.
Дедлайн серии12:28:44МСК12декабря; это верхняя wall граница, не обещание
длительности. После старта ни профили, ни budget, ни код/модель не меняются.
Работает tracked `campaign.py` с native progress reconciliation, прежними
idempotency keys и bounded history. Все8member и failure/unknown costs будут
собраны при terminal/current/released. Source adjudication и финальные выводы
остаются незавершёнными до окончания серии. Research/release ветки не merged
в main; live deployment выполнен из отдельного immutable experimental release.

## Остановки и продолжение 12 декабря

User2026-12-12 разрешает исправить `prepared-work-invalid`/`gateway_timeout` и
продолжить эту серию на той же модели/concurrency1, сохраняя готовые результаты.
Это отдельное разрешённое изменение после frozen Start: не переписываем protocol,
не заменяем завершённый control и не представляем смешанную серию как чистый тест
только compaction patch.128M/12h allowance остаётся прежним.

Первый control:4успешных Runtime Runs,2принятых checker results,186.733s и
1 115 522tokens complete. Продолжение генератора успешно сохранило2предложения,
но Server отверг весь пакет `prepared-work-invalid`: в слот `materials`, ожидающий
native material-set descriptor, был выбран индивидуальный JSON
`contractor.audit.result.v1`. Такой member присутствует в frozen context и
проходит Runtime slot/handle/media validation. Доменный приёмник ошибочно передавал
его байты как готовый descriptor.2предложенные гипотезы/проверки не приняты.
Native Audit completed/member succeeded не означает успешного продолжения.

[V547-008](../../tasks/done/v547-008-proposal-material-set-selection.yml) исправляет
границу: предложение выбирает индивидуальный readable member, Server знает
целевой Workflow и собирает singleton native set через существующие Artifact
retention/lineage/claim механизмы. Это не распознавание старого формата по payload,
не разрешение чужих refs и не новая модельная сериализация. Manual/initial/
deterministic prepared-work сохраняют собственный явный descriptor contract.
Проверки на PostgreSQL воспроизводят прежний отказ для context/own-Run членов;
после исправления принимают2проверки и создают читаемый native set. Несовместимый
member по-прежнему отвергает весь пакет. Полные затронутые Go packages:
274passed/0skips. Первая версия до исправления: оба положительных regression
сценария падали; промежуточные диагностические неудачи сохранены отдельно.

Candidate checker Run `run_b09fcb7f47778dba5a1f15852ded6fbd` получил
`gateway_timeout`00:39:18МСК; automatic window истёк00:44:18. Сам Gateway отвечал
на health, но LM Studio за существующим SSH forward был недоступен; даже router
в момент проверки не достигал192.168.1.217. Первичный срез не устанавливал
физическую причину. Последующее чтение журналов
с явными UTC bounds подтвердило `systemd-suspend`/`PM: suspend entry`21:35:17UTC
(00:35:17МСК), спустя несколько секунд после начала зависшего запроса.
Resume завершился22:20:00UTC(01:20МСК), затем NIC снова поднял link.
Это доказанный suspend model host; не lease loss и не доказательство нехватки
VRAM. Wake-on-LAN был отправлен, причинность пробуждения не установлена.
Доступ через `owrt` работает, прямой Mac→host SSH пока нет.
LM Studio status running/port1234 и тот же upstream Qwen подтверждены.
Native `retry-gateway` продолжил тот же invocation/StageExecution; Run succeeded,
новых Task/Run/Stage attempts0. Выполненные tool calls не переигрывались;
невернувшийся model response оставляет usage unavailable, не нулём.

На домашнем KDE установлен task-owned `kde-inhibit --power` для одного bounded
sleep process, наличие проверено в native PowerManagement PolicyAgent.
Он блокирует автоматический сон на время этой кампании. Отдельный watcher снимает
inhibitor при terminal/current experiment; hard expiry соответствует исходному
дедлайну12:28:44МСК. Общесистемные настройки сна не менялись. Первая попытка
system-wide inhibition потребовала interactive authentication; вместо изменения
прав использован доступный штатный механизм desktop session. Первая проверка
KDE cookie требовала `qdbus6 --literal`; запущенный inhibitor сверён и переиспользован,
дубликаты не создавались.

Server-only release `4c15c6fb908735746799de623917973b28b0a7d5` выкатили на
drained/paused boundary; production delta — только `auditservice/proposals.go`
и `auditservice/continuation.go` из verified implementation `5fa909574`.
Runtime/модель/prompts/config identities/compaction policy/budget не менялись,
migrations0. После source/binary/settings/receiver checks очередь открыта.
Все4готовых control Runs, их outputs/attempt counts и7export digests сохранены.
`make lint`,274Go PostgreSQL tests,21map browser cases и map build/check проходят;
owned test database удалена, отсутствие проверено. Изменение кода посреди серии
остаётся явным ограничением сравнения, а не поводом переписать готовую позицию.

На01:09МСК обе arms применили4committed checkpoints и получили3checker
results после compaction. В том срезе все сводки помещались в прежние
16KiB, живых size repairs0; дальнейшая экспозиция будет посчитана отдельно.
Длинный горизонт и превосходство профиля
по-прежнему не доказаны. Контрольные старые показатели crAPI repeat1:
20:53/5 435 762tokens/10checks против29:06/7 345 399/16; новые ранние остановки
нельзя называть улучшением эффективности.

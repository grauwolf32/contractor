# Повтор длинного source cycle:24KiB summary и одна size repair

Дата:2026-12-12. [V547-007](../../tasks/v547-007-summary-repair-long-cycle-repeat.yml).
Статус на01:26МСК: **running**, старт00:28:44МСК12декабря.
Control/crAPI repeat1 завершён после2принятых проверок; candidate имеет2принятые
проверки после восстановления того же checker Run. Остальные6позиций ещё не
отправлены. Очередь временно удерживает новые Runs для серверного исправления.
[Снимок остановок и восстановления](long-source-summary24-repair-20261212/incident-interim.json).
[Запуск и live metadata](long-source-summary24-repair-20261212/execution-start.json).
Наблюдатель и receiver healthy. Runtime и Gateway сохраняют serial admission1.
 Это новый эксперимент;
[все предыдущие результаты](long-source-cycle-continuation6-20261211/final-accounting.json)
и исходная готовая crAPI пара сохранены, включая failed generators, отмены и
qualification overhead. Предыдущий native current experiment finished/current,
все6Audit/96Runs released, traces полностью сверены.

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

[V547-008](../../tasks/v547-008-proposal-material-set-selection.yml) исправляет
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
в момент проверки не достигал192.168.1.217. Причина разрыва LAN не доказана:
не выдаём это за lease loss, нехватку VRAM или установленный sleep event.
Отправлен Wake-on-LAN; доступность затем восстановилась, причинность пакета не
установлена. Доступ через `owrt` работает, прямой Mac→host SSH пока нет.
LM Studio status running/port1234 и тот же upstream Qwen подтверждены.
Native `retry-gateway` продолжил тот же invocation/StageExecution; Run succeeded,
новых Task/Run/Stage attempts0. Выполненные tool calls не переигрывались;
невернувшийся model response оставляет usage unavailable, не нулём.

При этом обе arms уже применили4committed checkpoints и получили3checker
results после compaction до восстановления. Все сводки помещались в прежние
16KiB; живого size repair пока0. Длинный горизонт и превосходство профиля
по-прежнему не доказаны. Контрольные старые показатели crAPI repeat1:
20:53/5 435 762tokens/10checks против29:06/7 345 399/16; новые ранние остановки
нельзя называть улучшением эффективности.

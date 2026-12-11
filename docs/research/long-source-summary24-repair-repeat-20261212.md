# Повтор длинного source cycle:24KiB summary и одна size repair

Дата:2026-12-12. [V547-007](../../tasks/v547-007-summary-repair-long-cycle-repeat.yml).
Статус: deployment готов, квалификация ещё не начата. Это новый эксперимент;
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

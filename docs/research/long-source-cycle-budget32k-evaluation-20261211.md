# Длинный source cycle: повтор с лимитом компактора32768

Дата:2026-12-11. Статус: подготовлены новые immutable research identities;
первая квалификация прервана; новый receiver работает, разрешения исправлены,
структурная квалификация завершена; новый formal8 выполняется с admission1.
[V547-002](../../tasks/v547-002-compactor-capacity-repeat.yml).

Пользователь явно выбрал увеличение лимита ответа компактора в четыре раза:
8192→32768 tokens в обоих вариантах. Exact Qwen upstream, sampling, main
budgets, prompts, tools, Skills и60Tasks/60Runs/40hypotheses совпадают с
[исходной серией](long-source-cycle-evaluation-20261211.md). Порог сжатия
остаётся32768 tokens; это другая величина, чем лимит ответа компактора.
Существующие pinned identities сохраняют свои параметры и все исходы.
Production compaction/default rollout не выполняется.

Проверка реального объединённого каталога сравнивает целиком resolved Workflow,
Program и auxiliary policy после нормализации только новых identities и
maxOutputTokens; она проходит. Новая квалификация допускает до7 Tasks вместо4:
после двух settled checks генератор получает ещё ненулевой остаток Task/Run
бюджета. [Критерии квалификации](long-source-cycle-budget32k-20261211/qualification-protocol.json)
фиксируются до вызовов модели; semantic answers не используются для tuning.

Все8 исходных участников завершены и released; новые identities опубликованы.
После квалификации — отдельные8 позиций на тех же двух snapshots, два повтора
каждого варианта, global model admission1/maxInFlight1. Native human-review
останется unscored. Результатов повтора пока нет.


## Запрос пользователя на полный перезапуск

32768-output policy и оба новых профиля опубликованы на существующем демо;
Server binary, Runtime fleet, Qwen selection и admission1 сохраняются. Первая
qualification-control остановилась в наблюдателе на опциональном поле lease,
затем пользователь потребовал перезапуск. Audit audit_6f534401515093bf6f68ac39aef7290e
отменён и released; один child Run cancelled, cost unavailable — это не pass
и не нулевая известная стоимость. [Прерванная квалификация](long-source-cycle-budget32k-20261211/interrupted-qualification.json)
сохранена отдельно. Candidate и formal series тогда не запускались.

Новый приёмник работает на тех же endpoint/listeners с отдельным task-owned
inventory. Скрытого256-Run default нет: live CLI требует явных Run/byte/file
бюджетов. План8×60 +2×7 =494 Runs и объявленный10% резерв с округлением вверх
50 дают544 telemetry slots. Это запас хранения, не дополнительные вызовы модели.
Объём73 014 444 032 bytes и2 228 224 files покрывают соответствующие128MiB/4096
span per-Run bounds; проверено1,47TB свободного диска и пустой healthy inventory.
Старый spool и все gap markers сохранены.

[Readiness receiver](long-source-cycle-budget32k-restart-20261211/receiver-readiness.json),
[новые критерии до model dispatch](long-source-cycle-budget32k-restart-20261211/qualification-protocol.json).
Реальный HTTP regression принял494 разных Runs, восстановил счётчики и показал
видимое исчерпание, сохранив данные. Нативная квалификация обоих вариантов завершила received trace proof;
formal8 подготовлен под отдельной новой identity.


## Разрешения и продолжение текущей квалификации

В18:55MSK исправлен фактический маршрут cloudru2: Agent label `cloud-llm`
переопределяет Workflow credential. Старый managed credential разрешал старую
compactor policy, но не новую `eval_long_source_compactor_32k@1`; поэтому
первый Run с18:21 оставался `pending/preparing`, без allocations/model calls.
Созданы новый credential с прежними permissions плюс ровно одна exact policy
и новая immutable RuntimeConfig version; текущий label переключён CAS. Модель,
model aliases, sampling, Gateway и parallel/admission limits1 сохранены.
Тот же Run продолжил работу без замены и без рестарта Server/Runtime.
[Receipt без секретов](long-source-cycle-budget32k-restart-20261211/permission-repair.json).

Наблюдатель затем ошибочно отменил control Audit из-за retryable409 при GET
списка Task attempts. Все5 уже submitted Runs успешны и released;
1483524 tokens, synthetic USD0.1576124 с полным учётом. Непредставленная
шестая Task сохранена, native Audit остаётся `cancelled`, а не `completed`.
Повтор чтения исправлен: свежая первая страница, не более4 попыток;
мутации и model calls не повторяются. Все5 исходных Runs повторно сверены
со структурными критериями, без оценки/подбора semantic answers: received
traces/phase counts сходятся, есть committed checkpoint до submission;
продолжение на Task4 получило2 observations и по3 оставшихся Task/Run slots.
Повторно control не запускался. [Точный исход и продолжение](long-source-cycle-budget32k-restart-20261211/qualification-read-conflict.json).
Квалификация candidate завершилась:7/7 успешных released Runs,2145619 tokens
и synthetic USD0.2310199 с полным учётом. Итого structural qualification12/12
Runs,3629143 tokens, USD0.3886323;10 committed checkpoints,8 до accepted submit.
Все native phase/received trace counts сходятся.
[Квалификация без semantic tuning](long-source-cycle-budget32k-restart-20261211/qualification.json). Эти расходы
и отмена исключены из formal8 и сохраняются отдельным denominator.

На скрытый configuration rejection заведена отдельная
[V547-004](../../tasks/done/v547-004-placement-configuration-rejection.yml): явная
permanent preparation termination при отказе всех подходящих live Runtime,
с сохранением capacity wait для разрешённой занятой альтернативы. Изменение
Server проверено отдельно:871 Go tests без пропусков на реальном disposable
PostgreSQL, regression воспроизводится на старом коде; make lint проходит.
Исследование продолжает прежняя сборка, source fix не развёртывается внутри
измеряемой серии.


## Подготовленный полный повтор

Новая native identity — `experiment-ddaecfc3fe71b535d16d24e7b0514efe`,
8 заранее заданных позиций, maxInFlight1/global model admission1.
[Протокол до dispatch](long-source-cycle-budget32k-restart-20261211/protocol.json)
сохраняет оба native qualification state, все12 original Runs/costs, exact
source inputs, Qwen selection, profile/method pins,60Tasks/60Runs bounds,
compactor32768 и прежний критерий late ordinal>30. Результатов formal8 пока
нет; operational readiness не является сравнением качества.


## Повтор запущен

После commit протокола `da3a175216f8d95b3f8eaf9312d2a8e3af2d9c8d` native experiment перешёл
в `running/current`; первый control/crAPI Run выполняется.
[Native start и все8 позиций](long-source-cycle-budget32k-restart-20261211/execution-start.json).
Qwen selection/global admission1/maxInFlight1 сохранены. Supervisor проверяет
receiver health/capacity и received/native traces каждого released Run;
read-only GET конфликт перезапускает bounded list с первой страницы,
transient GET имеет до4 попыток, mutations не повторяются вслепую.
V547-004 закоммичена и закрыта после реального PostgreSQL и lint;
новая Server сборка в текущую измеряемую серию не включена.
Агрегатных результатов и доказательства late-горизонта пока нет.

Проверка фактического старта: первые2 released Run имеют
сверенные received/native trace counts; приёмник healthy, gapRecorded=false.
Это подтверждение доставки текущей серии, без вывода о качестве вариантов.

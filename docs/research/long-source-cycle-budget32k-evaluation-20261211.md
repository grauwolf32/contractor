# Длинный source cycle: повтор с лимитом компактора32768

Дата:2026-12-11. Исходный native повтор **отменён наблюдателем в20:29MSK**.
Пользователь разрешил [продолжение только оставшихся6 позиций](long-source-cycle-continuation6-20261211.md);
готовая пара сохранена. Новый план ready, ещё без model dispatch.
Сохранены2 завершённые позиции crAPI,1 прерванный control/VaultPay и5
неотправленных позиций. Модель Qwen и model admission1 сохранены.
[V547-002](../../tasks/v547-002-compactor-capacity-repeat.yml).

## Промежуточное сравнение одной завершённой пары

[Точные числа, failed Runs и source spot check](long-source-cycle-budget32k-restart-20261211/interim-comparison.json).
Это одна пара crAPI; native human review остаётся unscored. В обоих Audit
последний generator Run failed, хотя native member/Audit завершён как
succeeded/completed. Все41 Run этой пары имеют сверенные received/native
traces; повторной потери trace inventories здесь нет.

| Показатель | Control, метод4 | Узкий, метод5 |
| --- | ---: | ---: |
| Accepted model checks | 10 | 16 |
| Tasks / child Runs | 16 | 25 |
| Успешные / failed child Runs | 15 /1 | 24 /1 |
| Все токены, включая генерацию, compaction и сбой | 5 435 762 | 7 345 399 |
| Все токены на accepted check | 543 576 | 459 087 |
| Выводы checks после committed checkpoint | 8 | 13 |
| Committed checkpoints, всего | 19 | 27 |
| Токены compaction | 578 582 (10,64%) | 862 288 (11,74%) |

Новый профиль выполнил на60% больше проверок при на35,13% большем общем
расходе; на accepted check приходится на15,54% меньше токенов. Это пока
эффективность выполнения проверок, **не стоимость достоверного Finding**:
полная source adjudication не завершена. Один явный контрпример уже проверен
по exact source: candidate Task15 после compaction принят как supported,
хотя среди утверждённых полей ответа есть `name`, отсутствующее в
UserDetailsSerializer (его поля: user и available_credit; вложенные: email
и number). Это не оценка precision всех16 checks и не доказательство, что
ошибку вызвала compaction.

Оба конца цикла ограничены compaction при ещё ненулевом бюджете:
control generator Task16 завершился `summary_too_large` с44 оставшимися
Task/Run slots; candidate generator Task25 — `ineffective` с35 slots.
Повышение output ceiling8192→32768 не отменяет **отдельный16KiB UTF-8
лимит сохраняемой сводки** (`worker/compaction.py:47,467`). В candidate
неудачном Run последний measured afterPrompt=49695 всё ещё выше
trigger32768; сохранение checkpoint само по себе не доказывает, что
следующий полный prompt вернулся под порог. Native beforePrompt=36784
и afterPrompt=49695 сохраняются как измерения; это не изолированное
измерение причинного вклада одной сводки.

Late-условие ordinal>30 пока не достигнуто ни в одном варианте. Данные
показывают больше итераций исследования с узким профилем, но ещё не
доказывают качество на длинном горизонте или универсальный выигрыш.

## Ошибка наблюдателя и остановка

Прежний observer перестал наблюдаться после последней записи16:41:58UTC;
причина его выхода не установлена. Нативный контроллер продолжал model
серии, receiver оставался healthy. При переподключении observer ассистент
не восстановил KNOWN_RUNS перед первым capacity gate. Gate потребовал
полные480 свободных formal slots у уже использованного inventory, а
общий exception handler отправил native cancel. **Это ошибка ассистента
и исследовательской обвязки, не реальное исчерпание receiver.**

Control/VaultPay сохранён:13 submitted Runs,12 succeeded/1 cancelled,
3918245 известных tokens с partial coverage и synthetic USD0.4249529
с partial price coverage. Это не нулевые расходы и не полный сопоставимый
Audit. Все8 исходных identities и5 unsubmitted позиций остаются в отчёте.
Новых model retries, замен участников или изменений prompt/model не было.

[V547-005](../../tasks/done/v547-005-supervisor-resume-capacity.yml)
исправлена и проверена:24 deterministic tests и make lint прошли.
Пользователь2026-12-11 [выбрал продолжение6 позиций](long-source-cycle-budget32k-restart-20261211/continuation-proposal.json),
сохранив готовую пару. Новый [протокол](long-source-cycle-continuation6-20261211/protocol.json)
использует те же source/case/binding pins, Qwen/admission1; прерванный
VaultPay остаётся отдельным overhead. Подготовлен новый ready experiment,
модельные вызовы начнутся только после commit протокола. Исходный cancelled
эксперимент не редактируется и не выдаётся за полную успешную серию.

Следующие разделы сохраняют ход подготовки и запуска до этой остановки.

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

Все8 исходных R1 участников завершены и released; новые identities опубликованы.
После квалификации — отдельные8 позиций на тех же двух snapshots, два повтора
каждого варианта, global model admission1/maxInFlight1. Native human-review
останется unscored. На момент подготовки результатов повтора ещё не было; текущий срез приведён выше.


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

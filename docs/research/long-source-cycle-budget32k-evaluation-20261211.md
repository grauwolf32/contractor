# Длинный source cycle: повтор с лимитом компактора32768

Дата:2026-12-11. Статус: подготовлены новые immutable research identities;
первая квалификация прервана; подготовлен полный перезапуск после ремонта trace collector.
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

Развёртывание и вызовы начнутся после завершения и release всех8 исходных
участников. Затем — отдельные8 позиций на тех же двух snapshots, два повтора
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
видимое исчерпание, сохранив данные. Нативная квалификация перезапуска ещё не
началась на момент этой записи; formal8 останется gated до received trace proof.

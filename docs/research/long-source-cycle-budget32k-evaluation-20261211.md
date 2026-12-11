# Длинный source cycle: повтор с лимитом компактора32768

Дата:2026-12-11. Статус: подготовлены новые immutable research identities;
квалификация и formal dispatch ещё не выполнены.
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

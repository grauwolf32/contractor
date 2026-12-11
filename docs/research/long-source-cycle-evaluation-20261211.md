# Длинный source cycle: накопление результатов и compaction

Дата:2026-12-11. Статус: подготовка отдельной сравнительной серии.
[V547-001](../../tasks/v547-001-long-source-cycle-eval.yml).
Исходный [R2](narrow-audit-budget-repeat-20261211.md) сохраняется:85/85 успешных
Runs,20/25→24/26 точных выводов, почти равные полные tokens; compaction там не
вызывалась и не была выбрана. Последующее принятие@5 не меняет этот факт.

Новая серия сравнит методы@4/@5 в отдельных экспериментальных профилях с общей
реальной compaction. Текущая Qwen-модель сохраняется для Worker и compactor,
concurrency1 фиксируется до dispatch. Действующие immutable profiles4/5 и
существующие Audit/Eval pins не переписываются.

Проекты: crAPI Workshop —49 файлов/4047 строк/138103 bytes, VaultPay —
31 файл/1264 строки/35557 bytes выбранного исходного текста. Это существенно
больше34/49 строк R2, но по-прежнему знакомые намеренно уязвимые Playground
fixtures, не held-out корпус. [Точные snapshots и исключения](long-source-cycle-20261211/source-pins.json)
отделяют implementation от private oracle, spoiler README и тестов. Исходники
сохраняются побайтово; source comments всё ещё могут подсказывать модельной
проверке. Трафик к приложениям и исполнение exploits не разрешены.

В обоих вариантах compact1: ratio0.125, keepRecentGroups1, maxCompactions8,
includeReasoningfalse. При текущем объявленном окне262144 tokens порог равен
32768 tokens. Это общий контролируемый стресс, не естественный предел полного
окна и не сравнение compaction on/off. По60 Tasks/60 Runs/40 hypotheses,
один attempt, шесть часов/Audit. Два проекта × два повтора × два варианта:
восемь исходных участников, maxInFlight1. Общая граница Eval —12 часов и
128M observed tokens; exhaustion и unsubmitted сохранятся в знаменателях.

До formal dispatch потребуются bounded qualification каждого Workflow closure,
полученные traces и хотя бы один настоящий committed checkpoint; их стоимость
отдельна. Затем protocol фиксируется до просмотра formal результатов.

Методика и определения late/checkpoint exposure, primary full-token yield,
качества точных утверждений и bounded accumulation зафиксированы в
[описании проверки](../../tests/eval/long_source_cycle/README.md).
Поздние проверки имеют ordinal>30. Ранняя остановка, отсутствие late exposure
или checkpoint не будут названы доказательством устойчивости после сжатия.
Native human-review остаётся unscored; качество оценивается отдельно по
исходникам и точным ревизиям. Итогов новой серии ещё нет.

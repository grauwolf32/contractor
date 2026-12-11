# Длинный source cycle: накопление результатов и compaction

Дата:2026-12-11. Статус: все8 участников завершены и released; пользователь выбрал перезапуск после потери телеметрии.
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


## Квалификация перед основной серией

Два отдельных Project исключают перенос Findings между вариантами. Все8/8
qualification Runs успешны и released; полученные model/tool spans согласованы
с native счётчиками. Committed checkpoints:3 у control и2 у candidate, все до
принятой отправки результата/предложения. Прочитанные exact aliases подтверждают
тот же Qwen и для компактора. Расход control1344385 и candidate1248426 tokens;
synthetic USD0,1428205 и0,1340728, coverage complete. Эти затраты исключены
из formal знаменателей. Семантические ответы smoke не использовались для tuning.

[Квалификация и точные checkpoint/model metadata](long-source-cycle-20261211/qualification.json).
Установленный OTLP adapter не экспортирует model.phase. Фазы берутся из native
Runtime diagnostics, а compactor calls сопоставлены по точному выбранному
compactorModel alias внутри context_compaction interval. Одна лишь успешная
компрессия моделью не считается committed checkpoint.

[Основной protocol](long-source-cycle-20261211/protocol.json) фиксирует все8
исходных позиций. Native experiment
[experiment-b9a05742e877f5d3bac8215734ed541c](http://127.0.0.1:4174/evals/experiments/experiment-b9a05742e877f5d3bac8215734ed541c/overview)
подготовлен с maxInFlight1. Model/sampling/tools/Skills/RuntimeConfig равны,
source/tasks/scorers обязательны и равны; native model revision, Runtime build
и tool docstrings unavailable. Formal dispatch ещё не выполнен на момент
фиксации этого protocol. Дальнейшие результаты сохраняются отдельно от smoke.


## Начало основной серии

[Native start](long-source-cycle-20261211/execution-start.json) подтверждает running,
все8 исходных позиций, maxInFlight1 и global model admission1. Модель совпадает
с protocol; первый dispatch выполнен после коммита81da3847870d11a8a61942a222792a334aa21e1d.
Серия может занять несколько часов. Агрегатных результатов пока нет.


## Частичный исход: предел ответа компактора

Первые crAPI участники обоих вариантов завершили Audit с gap `execution-failed`
на генераторе: control на Task4, candidate на Task10. Это не решение
«полезных проверок больше нет». Native `compaction.lastCause=output_limit_exceeded`
и8192 output tokens указывают на общий предел ответа вспомогательной модели.
Control не успел сохранить checkpoint этого Run; candidate сохранил один,
затем следующая попытка сжатия того же Run отказала. Пустые `termination` и
`diagnostics.items` не отменяют этого наблюдения из Runtime diagnostics.
[Точная частичная evidence](long-source-cycle-20261211/early-failures.json).

Все8 исходных позиций продолжают выполняться без изменения frozen protocol,
лимитов или выборочных повторов. Короткая четырёхзадачная квалификация не
доказала достаточность8192 на более длинном продолжении. Предложен отдельный
[полный повтор с32768 output tokens компактора](../../tasks/v547-002-compactor-capacity-repeat.yml),
на той же Qwen и при том же admission1, после завершения и учёта этой серии.
Пользователь затем явно выбрал четырёхкратное увеличение8192→32768 для повтора;
production defaults этим решением не меняются.


## Завершение исходной серии и потеря телеметрии

Все8 исходных Audit и80 Runs сохранены/released:72 успешных Runs,8 отказов,
21108515 native tokens, usage и synthetic price coverage полны у8/8 участников.
Native human-review остаётся unscored/inconclusive.
[Итог учёта и instrumentation](long-source-cycle-20261211/instrumentation-outcome.json),
[полная native evidence](long-source-cycle-20261211/native-evidence.json).

Трассы согласованы у54/80 Runs; у26 последних нет received spans. Приёмник
переиспользовал общий исторический spool и достиг скрытого лимита256 разных
Run IDs. Native exporters сообщают retryExhausted/flush_failed, receiver-events —
run_count_bound. Это ошибка подготовки кампании: ёмкость не проверялась на весь
длинный горизонт. Старый collector-gap содержит более ранний415 и не удалён.
Данные80 Runs и их стоимость не превращены в успешную серию после исправления.

Committed checkpoints по native diagnostics —51, по полученным timed witnesses —31.
Назначенных late checks с ordinal>30 нет. Первые три сопоставимые пары дали
interim agent correctness15/16 control против14/18 candidate; это неполная
оценка, без независимого reviewer, не итоговое сравнение всей серии. Вывод об
устойчивости/превосходстве на длинном горизонте не установлен.

Пользователь явно выбрал новый полный запуск и отверг скрытый256-Run лимит.
[Повтор с32768-output компактором](long-source-cycle-budget32k-evaluation-20261211.md)
использует отдельный inventory с явным бюджетом всей кампании, проверкой
ёмкости/доставки до dispatch и остановкой по наблюдаемой потере телеметрии.

# Крупный исходник: development-проверка графа и свежих annotations

Срез 3 декабря 2026 года. Для [V539-002](../../tasks/v539-002-large-cross-file-graph-evaluation.yml)
проведены пять development Runs на существующем demo. Граф построился,
но ни один Run не опубликовал требуемый результат. Передача свежих annotations
от producer к consumer не подтверждена. Формальные G/A не заморожены и не
запущены; предложенные 24 + 60 мест не являются измеренным denominator.

[Машиночитаемые evidence](../../tasks/evidence/v539-002-graph-scale-development.json)
содержат native identities, параметры, exact source hashes, конфигурации,
исходы, diagnostics и полный известный model cost. Это обычные Runs в task-owned
Project с `kind=evaluation`,
а не завершённые Managed Evals с verdicts. Исторические I1/M1/R2/S3 не меняются.

## Исходник и сравнимость

Выбран приватный снимок Contractor `309cdd94b281314c52125370fea39d74a8b08e00`:
1 452 файла, из них 1 122 Go и 330 Python; 13 178 622 байта исходника.
ZIP занимает 3 139 393 байта, SHA-256
`6b97a6e9d5493acdfa5bce6c018b31f3a34b72c754827f57b7923be30d4024fe`.
Для каждого из пяти native Run исходный ZIP скачан по точной ревизии и
проверен по этому digest. Фильтр, все file hashes и параметры ZIP сохранены
в evidence; исполняемый исходник во время подготовки входа не менялся.

Выборка состоит из `.go`/`.py` под `internal/` и `runtime/src/`, исключая
`_test.go`, `testdata`, `fakes` и компоненты пути, заканчивающиеся на `test`.
В ней остались десять generated/protocol файлов объёмом 3 781 172 байта.
Фраза об исключённых generated protocol stubs в первых трёх постановках
оказалась неточной; одинаковые фактические ZIP и file hashes сохраняются.
Поздние producer-постановки исправляют описание. Конфигурация, deployment,
tests и private oracle в ZIP не добавлялись. Исходный ZIP в репозиторий не
публикуется; он удерживается штатным Artifact task-owned Project.

Development-цель — пассивная проверка `Importer.DoImport` и ограничения путей
Git entries. Она исключается из будущего formal corpus. Никаких запросов к
проверяемому сервису и исполнения исходника не разрешалось. Поздние producer
постановки отдельно разрешают штатные annotation tools и запрещают изменение
исполняемого кода. Нативного exported workspace package нет, поэтому
неизменность программы после annotation publication здесь не доказана.

Первая graph/no-graph пара использует `eval-i1-graph@3` и `eval-i1-shallow@3`.
У AgentTemplates совпадают instructions, runtime, sandbox и все прочие поля;
отличаются ровно девять graph operations. Source, параметры, recovery-off,
настроенная модель и policy совпадают. Debug включён до dispatch. Development
допускался без формальной фиксации корпуса, software pins и concurrency;
эти Runs нельзя выдавать за formal ablation.

## Нативные исходы

| Development Run | Исход | Model calls | Total tokens | USD, reported |
| --- | --- | ---: | ---: | ---: |
| graph `run_80a443f0fc160bc6a634067b30c7b825` | `worker_budget_exhausted`, total tokens | 32 | 2 006 830 | 0.09765787 |
| shallow `run_b9f6392a50f1b77c7ddaf21670f40739` | `worker_budget_exhausted`, total tokens | 31 | 2 065 540 | 0.14298508 |
| producer@1 `run_cab2ffd8d0b407284f7615d24ff7bd9f` | `worker_compaction_failed`, `summary_too_large` | 19 | 447 481 | 0.050894914 |
| producer@2 `run_e430074a3e68fe8580db6e532b361afc` | `worker_compaction_failed`, `ineffective` | 11 | 226 690 | 0.01309891 |
| producer@3 `run_d9280a984d948335fc980887af0e4a70` | `worker_compaction_failed`, `output_limit_exceeded` | 26 | 1 331 068 | 0.044211265 |

Итого **0/5 опубликованных результатов**, 6 077 609 native tokens,
**USD 0.348848039**, 119/119 priced calls, coverage complete, pending false.
В сумму входят шесть compactor calls, включая неудачные; они не считаются
повторно как отдельная кампания. Это reported billed cost, без предположений
об экономии cache и без выдуманной цены подготовки корпуса/review.

У всех пяти Runs allocation status `released`, native diagnostic reports
complete, OTLP flush succeeded, dropped spans 0. Счётчики business tool calls
сошлись с наблюдаемыми spans: 57, 57, 39, 15 и 40. Метрики Run дополнительно
содержат по два `telemetry.export`. Это проверка доставки, а не утверждение
о полном SDK capture. Текущий software snapshot стенда записан с явным
ограничением: он не заменяет будущую immutable pin каждого allocation.

Зависимый native-hint consumer не отправлен: ни один producer не опубликовал
report/state/diff package. Это одно unsubmitted development место без Run,
а не успешный consumer, нулевая стоимость исполненного consumer или скрытая
замена неудачного producer. Все пять попыток остаются отдельными исходами.

## Что показали инструменты

`graph_summary` в первой паре построил 34 400 nodes и 78 134 call edges,
нашёл пять entrypoints и разобрал все 1 452 файла: parse errors 0,
omitted files 0, `coverage.incomplete=false`. Его native duration — 4 511 ms;
это весь запрос, включая подготовку, а не отдельное измерение CPU/index build.
Единственным graph-вызовом этой ветви был `graph_summary`; навигация по
длинному пути не продемонстрирована. Полное parse coverage не доказывает
полноту семантического call graph, особенно при динамической диспетчеризации.

Обе первые ветви исчерпали общий 2M-token бюджет без report. Из разницы
стоимости нельзя заключить преимущество графа: полезного опубликованного
результата нет у обеих ветвей, случай один и это development-пара.

## Почему handoff пока не готов

Первая producer-конфигурация переиспользовала `compact@1` и установленный
`compactor@1`. Три checkpoints были применены, четвёртая попытка дала
`summary_too_large`. Native compactor policy допускает 56 000 output tokens,
а Runtime принимает summary не более 16 KiB UTF-8. Runtime правильно
отказал в публикации; общий Worker prompt и необязательная инструкция
не называют этот численный предел. Это обнаруженная возможность улучшить
входной контракт модели, не доказательство достаточности такого изменения.

Следующая конфигурация через существующие immutable ModelPolicy/Workflow API
оставила ту же настроенную модель, уменьшила compactor output ceiling до
2 048 tokens и убрала просьбу к passthrough Worker делегировать самому себе.
Summary 3 706 байт заменил 37 863 байта выбранной истории, но prompt остался
31 188 tokens при threshold 25 000; следующая проверка завершилась
`ineffective`. Для третьего producer threshold увеличен до 100 000 tokens.
Он выбрал 219 569 байт истории, но compactor достиг output ceiling. Меньший
token cap сам по себе не доказал выполнимость summary-контракта.

Новые Runtime mechanisms, retries, repair, модель и production defaults
не добавлялись. Собственные пробные конфигурации исправлялись до formal
admission; потери предыдущих попыток сохраняются. Demo Server/Runtime не
перезапускались и его база не мигрировалась этой работой.

## Следующее решение

[V539-005](../../tasks/done/v539-005-worker-compactor-output-guidance.yml) предлагает
малое изменение существующего Worker compactor: сообщать модели byte ceiling
из того же Runtime constant, сохраняя строгие guards, one-call owner и учёт
стоимости. Это отдельный prerequisite; code change на этом срезе ещё не выполнен.
Пользователь 3 декабря согласовал малый фикс, scoped Runtime update на
существующем demo и не более двух новых development Runs producer → consumer
с той же моделью. Более простой вариант — оставить этот preflight-срез —
не выбран. Результаты следующих попыток будут отдельным продолжением.

До прохождения prerequisite и handoff formal G/A остаются pending. Корпус с vulnerable/protected/unresolved
cases, private oracle, stress rules, scoring controls, source equality после
handoff и frozen capacity ещё предстоит подготовить и проверить. Польза
графа, ценность свежих annotations и устойчивость к wrong/ambiguous hints
по этим пяти отказам **не установлены**. Это результат feasibility-проверки,
не окончательный ответ на вопросы исследования.

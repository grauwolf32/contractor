# Worker compaction:24KiB и одна попытка пересжатия

Решение пользователя2026-12-11, [proposal0065](../proposals/0065-bounded-compaction-summary-repair.md).
[V547-006](../../tasks/done/v547-006-bounded-summary-size-repair.yml) — код и проверки;
[V547-007](../../tasks/v547-007-summary-repair-long-cycle-repeat.yml) — следующий
отдельный повтор после полного release текущей серии. Исправление полностью проверено, пока не развёрнуто.

Существующий16KiB предел был заявлен и в prompt, и в валидаторе. Повышение
лимита provider output8192→32768 tokens его не меняло. В завершённых crAPI и
VaultPay парах4 последние generator Runs failed:3 summary_too_large,1 ineffective.
При `summary_too_large` поле summaryBytes содержит размер **предыдущей успешно
сохранённой сводки**, не отвергнутого ответа. По существующим content-free traces
нельзя восстановить точный размер отвергнутого summary; не выдаём его за12–16KiB.
Сводка и первоначальный task prompt также имеют разную судьбу: history можно
сжать, ведущий prompt остаётся. Увеличение accepted bytes не отменяет проверку
`ineffective` по первому measured полному prompt после checkpoint.

Выбранный вариант: Worker принимает максимум24KiB UTF-8. Первая попытка
получает target12KiB, повторная —8KiB. Это guidance; hard acceptance cap у
обоих24KiB. Политика с maxModelCalls2 разрешает одну вторую попытку только
после корректного непустого JSON summary, превышающего hard cap. Runtime
повторно использует **тот же redacted input** с фиксированным указанием
сократить сводку. Отвергнутый текст не добавляется в следующий request;
байтового обрезания и третьего вызова нет. Private values проверяются до
решения о repair. Форматные, provider/output-limit и остальные ошибки
не получают size repair.

Обе попытки учитываются в compaction phase и cumulative budget. Compactor
maxTotalTokens общий для обеих; отсутствие usage остаётся unavailable.
Deadline и cancellation исходного invocation проверяются перед каждой
попыткой/commit. Две попытки — один checkpoint attempt; единственный
подтверждённый marker открывает новые call windows. Если оба ответа не
подошли, window не обновляется. Policy1 сохраняет один вызов. Planner
сохраняет policy1,16KiB и свой прежний failure contract.

Изменены Go/Python validators и schema/fixtures для Worker policy2; Planner
границы проверяют1 отдельно. Canonical fixtures и required-member/mutation
матрицы пересобраны штатными generators. Это без новых API fields, стратегий,
состояний или persistent stores. Исторические результаты остаются на прежних
снимках; исправление не доказывает long-cycle quality само по себе.

Предварительная проверка:519 Worker/Audit/wire tests passed,0skipped. Новые
regressions поведенчески падают на прежнем коде; тестируется реальный ADK
Worker и сборка Audit partial results, вызовы модели в этих тестах scripted.
Покрыты ASCII/Unicode граница24KiB, успешный repair/единственный marker,
повторно oversized/invalid/unsafe/output-limit, policy1, cumulative compactor
budget, invocation budget/deadline, отмена во время второй попытки и два
последовательных восстановленных checkpoints. Полный Runtime gate:7331passed,151declared skips,650selected compaction cases;
оба release-report verifier прошли. Go/wire/lint gates прошли; live repair
ещё не проверен. [Точное verification evidence](../../tasks/evidence/v547-006-summary-repair-20261211.json).

Повтор сохраняет Qwen, inference sampling, основные prompts/tools/Skills,
60Tasks/60Runs,8 исходных позиций и128M observed token allowance. Сначала
terminal/current/released текущей шестёрки и сбор evidence, затем отдельный
verified build, новая compactor policy/точные permission pins, полный trace
budget и qualification. Только после commit нового протокола — новый Start.
Измеряем стоимость каждой попытки и actual ordinal>30 exposure; не форсируем
число проверок и не заменяем неудачные позиции.

Полный wire gate прошёл при последовательном запуске Go packages:
452 fixtures,509 Go shared tests,329 Python shared roots;1875 Python cases
passed,1 optional disk-heavy test skipped и не считается покрытием. Первый
параллельный запуск получил7 PostgreSQL failures; все7 прошли отдельно и
затем весь gate прошёл с `GOFLAGS=-p=1`. Причина первоначального сбоя не
установлена; история сохранена, ошибки не выданы за pass. Полный touched Go
suite и `make lint` прошли. Тестовая база удалена и отсутствие проверено.

Первый полный Runtime attempt сохранился как failed:17ffuf cases использовали
неподходящий Homebrew2.1.0, ещё1mutation case читал промежуточную fixture matrix.
Итоговый полный gate повторён на окончательных bytes со штатным2.3.0 и прошёл.
Эти ранние failures не приписываются исправлению и не скрываются в pass count.

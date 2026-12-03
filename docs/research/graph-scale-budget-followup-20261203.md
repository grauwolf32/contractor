# Крупный preflight с общим бюджетом 4M

Срез 3 декабря 2026 года; продолжение
[пяти первых development Runs](graph-scale-development-20261203.md) и
[одного corrective producer](graph-scale-compactor-followup-20261203.md).
[Native evidence и receipts](../../tasks/evidence/v539-002-budget-followup.json)
сохраняют новую пару отдельно от прежних шести неудач.
Все восемь — обычные Runs в task-owned Project с `kind=evaluation`;
формального Eval experiment нет.

Пользователь выбрал увеличение бюджета. Новый immutable ModelPolicy
`eval-graph-scale-budget4m-20261203@1` изменяет только total tokens 2M → 4M.
Producer и consumer используют его одинаково, прежнюю GLM-модель, порог
compaction 100k, helper policy с output ceiling 8 192 tokens и тот же
проверенный Runtime source override. Development ceiling — восемь actual Runs;
после этой пары он исчерпан. Formal G/A не зарегистрированы и не запускались.

## Публикация producer и точная передача

`run_fd0b262cff3ed90aa988766179cdcdf7` с
`eval-graph-scale-producer@5` завершился `succeeded` и опубликовал report,
workspace state и diff. Он использовал **1 281 503 tokens**, 26 model calls,
**USD 0.03983124**, 26/26 priced calls; compactor не вызывался.
Это меньше прежнего 2M ceiling: причинную пользу увеличения бюджета этот
единичный успех не устанавливает.

State декодирован существующим Runtime owner; его diff точно совпал с
опубликованным. Existing annotation scorer подтвердил, что программный код
менялся только добавлением canonical annotation comments. Четыре trace hints
имеют `target=unknown`, не совпадающий с заданным target; они сохранены без
исправления и не получают structural-valid credit. Семантика девяти hints
не оценена; корректный синтаксис не доказывает верность claims.

Consumer получил исходный ZIP с тремя неизменёнными native sidecars:
producer report, state и diff. Все **1 452 исходных файла побайтно совпадают**
с исходным development tree; overlay не применялся к программе. Фактически
принятый Run input скачан по exact revision и совпал с подготовленным bundle.
Trace показывает успешные `read_file` для `research-support/trace.diff`
и `research-support/producer-report.md`. Передача и чтение hints доказаны;
их полезность из этого не следует.

## Consumer дошёл до отдельного предела compactor

`run_5402ae260bc8de92cba251461841069e` с
`eval-graph-scale-shallow@5` завершился `failed`:
`worker_compaction_failed(output_limit_exceeded)`. Отчёт не опубликован.

| Фаза | Calls | Input tokens | Output tokens | Total tokens |
| --- | ---: | ---: | ---: | ---: |
| Main | 37 | 2 276 494 | 201 578 | 2 478 072 |
| Compaction | 1 | 89 561 | 8 192 | 97 753 |
| Всего | 38 | 2 366 055 | 209 770 | **2 575 825** |

Стоимость consumer — **USD 0.2060185075**, 38/38 priced calls, complete,
pending false. Первый checkpoint запрошен при main prompt **102 986 tokens**;
compactor получил document 325 053 bytes. Он исчерпал свой output ceiling;
generation осталась 0, summary не принят. Общий 4M budget не исчерпан.
Вызовов finalization нет. Причина расходования output на текст или reasoning
не установлена: compactor span содержит usage metadata без message content.
Не добавлялись retries, truncation или ослабление строгого summary guard.

## Debug, стоимость и границы результата

Оба Run имели `planner-worker-stress-debug` до dispatch и исполнились только
на `local/v536-compactor`. Allocations released. У producer получены 74 spans
и 43 business tool calls, у consumer — 117 и 72; native и trace counts
совпали, dropped 0, final flush succeeded. Это проверенная доставка объявленных
spans, не полный SDK capture и не доказательство наличия compactor message body.

Новая пара: **1/2 публикаций**, USD **0.2458497475**, 64/64 priced calls,
3 857 328 tokens. Все development-блоки: **1/8 публикаций**, семь failures,
USD **0.6500675015**, 217/217 priced calls, **11 967 302 tokens**. Единственная
публикация — producer package; опубликованных source-review reports нет.
Producer cost учтён один раз. Неотправленные consumer-места прежних блоков
не считаются actual Runs и не получают нулевую вымышленную стоимость.

Large-source hydration, graph activation и native producer → consumer handoff
демонстрируются. Успешный сквозной review, польза графа, качество свежих hints
и устойчивость к wrong/ambiguous hints остаются неизвестными. Восемь development
Runs не заменяют предложенные formal G/A; их corpus/oracle/scoring/capacity
ещё не заморожены. Дополнительный development Run не отправлялся.

Следующее предложение агента — поднять только compactor output ceiling
8 192 → 32 768 и повторить один consumer с уже сохранённым producer package.
Это девятый development Run, поэтому нужен отдельный выбор сверх прежнего
потолка. Новый producer и production code не требуются; summary guard 16 KiB
сохраняется. Альтернатива — оставить preflight inconclusive. Выбор пользователя
ещё не получен; это не отправленный Run и не новый результат.

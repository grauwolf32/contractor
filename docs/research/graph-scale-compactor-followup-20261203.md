# Продолжение крупного preflight после уточнения compactor prompt

Срез 3 декабря 2026 года; продолжение
[первых пяти development Runs](graph-scale-development-20261203.md).
Пользователь согласовал малый фикс, scoped demo Runtime update и максимум
два дополнительных Runs producer → consumer с той же моделью.

[V539-005](../../tasks/done/v539-005-worker-compactor-output-guidance.yml)
завершён: Runtime сообщает compactor существующий предел 16 384 байта UTF-8
из того же constant, которым проверяет ответ. Новых guards, retries, repair,
лимитов и моделей нет. Full Runtime: 7 233 passed, 154 declared skips;
все шесть process-вариантов выбора compactor и lint прошли. Проверка actual
ADK requests подтверждает инструкцию на обоих checkpoints.

## Runtime update

После завершения соседнего HTB-развёртывания взят текущий Runtime baseline
`866869b5207023d025babf53ff32cbb3c4cede54`. Поверх него применён только Runtime
diff из `294d4868fedf01ebd52f4dde3a2cc0367c91e28e`; зависимости совпадают.
Собственный compactor suite на этом staged baseline прошёл. Изменения fact
recovery и Audit finalization этим развёртыванием не устанавливались.

Обновлён один свободный `runtime-local-1`. Его рабочие каталоги, PKI и
операционные аргументы сохранены; application source и добавленный
`local/v536-compactor` — объявленные изменения. Первая попытка автоматически
откатилась из-за неверной проверки неизменности `instanceId`: он штатно
создаётся заново при каждом старте. После исправления проверки новый Runtime
зарегистрирован как `runtime-fc6fe10c-2a40-4ad5-8971-e4f710cf0fb3`, четыре
слота доступны, загруженный compactor source проверен по SHA-256.

Обе временные остановки admission завершены восстановлением очереди;
model selection, Server, схема и бизнес-данные этой операцией не менялись.
До полного rollout исследование требует placement child `local/v536-compactor`.
После другого рестарта этот child должен остаться недоступным либо получить
проверенный source; молча отправлять исследование на непроверенный Runtime
нельзя. Deployment ledger и предыдущий rollback сохранены в
[evidence](../../tasks/evidence/v539-002-compactor-followup.json).

## Один отправленный producer, consumer недоступен

Run `run_a97dfe5dafce8118c5e7b1d221841c86` использовал
`eval-graph-scale-producer@4`, прежнюю GLM-модель, тот же исходный ZIP,
порог context ratio 0.1 и общий 2M-token budget. Compactor output ceiling
исследовательского policy был 8 192 tokens; это дополнительное отличие от
последней попытки с 2 048, поэтому этот блок не изолирует причинный эффект
изменения prompt. Параметры и identities зафиксированы до dispatch.

Нативный исход — `failed`, `worker_budget_exhausted(total_tokens)`:
34 model calls, 2 014 489 input + 17 876 output = **2 032 365 tokens**.
Стоимость **USD 0.055369715**, 34/34 priced calls, coverage complete,
pending false. Все model calls относятся к основному Worker: **compactor
не вызывался**, его diagnostics остались generation 0 / attempts 0.
Следовательно, новый prompt ещё не получил live-проверку самого compactor.

Приняты 15 annotation mutations, четыре annotation-вызова отклонены.
Среди отклонений есть повторное указание прежней `definition_line` после
вставки комментария: успешный вызов уже вернул новое положение декларации.
Это не доказанный дефект tool adapter и не основание ослаблять проверку.
Последние наблюдаемые model actions — `changed_paths`, `diff`, затем запрос
`rollback_changes` и `grep`; принятой публикации report/state/diff нет.
Неопубликованные правки workspace не подменяют producer package.

Исходный ZIP скачан по native Run revision: его SHA-256 совпадает с первыми
пятью Runs. Native placement — только `local/v536-compactor`, allocation
released. Debug delivery verified: 62 business tool spans совпали с native
tool calls, dropped 0, flush succeeded. Полный SDK capture не заявляется.

Зависимый consumer не отправлен из-за отсутствующего опубликованного пакета.
Неудачный producer не заменён новым, его стоимость сохранена. Из двух
дополнительно разрешённых actual Runs выполнен один; потреблять второе место
без допустимого входа нет оснований.

## Следующий выбор и его исполнение

По двум preflight-блокам вместе: **0/6 публикаций**, USD **0.404217754**,
153/153 priced calls, 8 109 974 tokens. Denominators прежних пяти попыток
сохранены отдельно; formal G/A по-прежнему не заморожены и не допущены.
Польза графа и свежих annotations не установлена.

Агент предложил ratio 0.05 при той же модели и 2M budget. Пользователь
3 декабря выбрал увеличение бюджета. В новой паре изменён только общий
token ceiling: 2M → 4M; порог context 100k и остальные пределы сохранены.
Общий потолок actual development Runs установлен в восемь. Этот выбор
не меняет исход и denominator данного блока; результат новой пары записан
[отдельно](graph-scale-budget-followup-20261203.md).

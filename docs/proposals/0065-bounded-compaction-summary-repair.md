# Ограниченное восстановление слишком длинной сводки Worker

Решение пользователя2026-12-11: увеличить предел принимаемой сводки16→24KiB
и добавить одну попытку пересжатия на той же модели. Текущую серию не менять;
после её завершения повторить сравнение с Qwen и concurrency1.

Сейчас16KiB — намеренный Runtime contract, не случайная ошибка byte/token
conversion. Prompt сообщает его, валидатор проверяет UTF-8 bytes. Output32768
из ModelPolicy ограничивает provider tokens; это другая величина. Существующий
`ineffective` проверяет и byte reduction, и полный prompt после checkpoint.
Повышение byte ceiling не гарантирует прохождение этого второго ограничения.

Runtime Worker owns parsing, validation, repair admission and marker commit.
Новая compactor policy с maxModelCalls2 разрешает **до двух** one-shot calls
на один checkpoint. maxModelCalls1 по-прежнему разрешает только один вызов.
Planner сохраняет собственный one-call contract; общий validator допускает
1..2, Planner проверяет1 на своей границе. Никаких новых config fields,
стратегий, persistent stores или compatibility readers.

Первая попытка получает hard ceiling24KiB и рекомендованный target12KiB.
Только корректный непустой JSON summary, превышающий24KiB, допускает вторую
попытку. До неё Runtime проверяет отсутствие secret/private endpoint values,
сохраняет тот же checkpoint plan, повторно проверяет deadline/cancellation и
общий invocation budget. Второй запрос использует исходный redacted history
и previous summary, фиксированное указание сокращать до8KiB; отвергнутый текст
не добавляется. Вторая попытка валидируется по тому же24KiB hard ceiling и должна быть
меньше заменяемой evidence. Проверка размера предшествует проверке уменьшения:
слишком большой первый ответ допускает size repair и при малой исходной history.
Это guidance8KiB, не молчаливое обрезание данных. Повторно большой summary,
invalid/empty/output-limited reply, provider error, unsafe output или
ineffective заканчивают checkpoint обычным failure; третьего вызова нет.

Оба calls записываются в compaction phase и cumulative invocation usage;
maxTotalTokens компактора проверяется суммарно по двум calls. Один plan,
одна attempts единица checkpoint progress, максимум один marker и одно
обновление call windows после успешного commit. Лишний вызов не увеличивает
число успешных checkpoints и не сбрасывает budget. Rejected bytes не попадают
в обычные diagnostics/marker/state. Summary/repair остаются invocation-local.

Альтернатива: только поднять ceiling64KiB и оставить один вызов. Проще, но
быстрее увеличивает возвращаемый prompt и переносит предел. Пользователь
выбрал24KiB + одну попытку. Reopen, если следующий frozen repeat покажет
`ineffective`, исчерпание checkpoint quota или отсутствие ordinal>30: тогда
нужна отдельная работа над несжимаемым task prompt/result handoff, не ещё
одно незаметное повышение лимита. Нынешние thresholds/prompts/profiles
основных агентов и их модель остаются прежними.

Повтор — отдельная immutable identity после terminal/released текущих6
позиций. Те же8 позиций, sources, reviews, work budgets, sampler и модель.
Меняются Runtime build, принимаемый summary ceiling и opt-in compactor policy
maxModelCalls2. Все failed calls и repair tokens включаются в стоимость.
Квалификация и полный trace budget фиксируются до model dispatch. Старые
результаты/overhead сохраняются; ни один success не переписывается.

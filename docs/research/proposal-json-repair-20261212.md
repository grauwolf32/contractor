# Исправление JSON correction генератора

Дата:2026-12-12. [V547-009](../../tasks/v547-009-proposal-json-correction.yml).
Статус: локальное исправление проверено; короткая native qualification
[зафиксирована до dispatch](proposal-json-repair-20261212/protocol.json), ещё не запускалась.
Все8позиций/167Runs предыдущей серии сохраняются; повторения нет.

## Наблюдавшаяся причина

Run `run_baeae370654082d9c63eaafcac7d70bd`, candidate/crAPI repeat1, остановился
в main phase. Единственный submit_hypothesis_proposals был отклонён: encoded
`work_json`1491characters содержит JSON syntax error line1/column1324. Runtime
вернул generic tool_input_invalid «Invalid proposal content or selected binding»,
без имени аргумента и места ошибки. Сохранённых proposals нет.

Следующий model response на той же Qwen получил finish_reason=length:
32768output tokens целиком в reasoning. Содержимое reasoning не публикуется;
метаданные показывают1249строк/135уникальных и до86повторов одного предложения.
Последний вызов занял151.533s из200.310sWorker duration. Всего main11calls,
294527tokens; compaction/finalization0. Это не нехватка лимита для обычного
пакета: предыдущая попытка submit занимала3372output tokens.

## Исправление и границы

Тот же строгий parser теперь возвращает declared field и Runtime-authored
коррекцию. Syntax errors показывают line/column, duplicate keys и NaN/Infinity
получают статическое объяснение. Содержимое аргументов, supplied aliases/keys/
values, snippets и native parser exception strings не копируются в ошибку.
Сообщение предлагает явно отправить исправленные аргументы тем же инструментом,
без описания процесса исправления. Rejection по-прежнему permanent для данных
этого вызова, не пишет Artifact и учитывается как один обычный failed tool call.
Исправленная следующая модельная попытка проходит прежние schema/binding/budget/CAS
checks. Автоматического JSON repair, relaxed parsing или скрытого retry нет.

Реальный callable regression воспроизводил отсутствие поля на старом коде;
после исправления78focused tests проходят. Полный `make test-runtime`:
7331passed/151declared skips,650compaction cases; skips не считаются покрытием.
Первый lint нашёл длинные строки в новых тестах; форматирование исправлено,
повторный полный lint выполняется после подготовки qualification manifests.

Новый diagnostic не гарантирует, что любая слабая модель исправится. Живой
результат будет опубликован как отдельная ограниченная квалификация, не как
доказательство нового общего качества профиля или исчезновения всех output limits.

## Выбранная короткая проверка

User2026-12-12 выбирает короткую проверку этой ошибки, не повторяя готовые позиции.
Два authored benign cases: malformed work_json и malformed hypotheses_json.
Одна маленькая новая Python fixture с утверждением о clamp0..10 для целых входов.
Каждый новый Audit допускает один intentional rejection, явный corrected save
того же intended assertion/check и одну новую статическую проверку. Ни один
готовый результат старой серии не используется как незавершённый или переигрывается.

Исходная Qwen и temperature0.6 сохранены, model/compactor aliases прежние,
global admission1. Для qualification tighter immutable policies ограничивают
generator20calls/checker16calls,32tools и1Mtotal tokens на Worker; output caps
сохраняются32768/16384. Максимум2Audits×2Runs,4MWorker tokens и600sнаAudit.
Снижение qualification caps и синтетический сценарий исключают вывод об A/B
производительности на больших проектах. Все неудачные исходы/unknown usage
сохраняются; выборочных замен или prompt tuning по ответам не будет.

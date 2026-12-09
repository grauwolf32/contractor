# Source checklist с точными документами

Дата: 2026-12-09. Задача [V537-001](../../tasks/v537-001-source-checklist-documents.yml).
Статус: реализация и детерминированные проверки завершены; live-сравнение ещё
не завершено. Этот промежуточный текст не утверждает улучшения качества.

## Изменение

`source-checklist@5` → `audit-source-check@6` передаёт каждому назначенному
check необязательный точный `material` или обычный `materials`-набор. Документы
проходят через существующие Artifact/Audit preparation, авторизацию, фиксацию
ревизий и локальные Run bindings. Новых транспортов, хранилищ или API нет.
Отсутствие документов допускает source-only исполнение.

Workflow использует существующие document-aware template/instructions@5,
сохраняя authored `audit_completion_worker@1` и потолок ответа 4096 токенов
старого checklist. Прямой выбор workflow@5 повысил бы authored ceiling до 16384
и смешал бы эффект документов с изменением бюджета. Все limits, batch size 2,
три attempts и passive policy профиля@4 сохранены. Старые bytes/digests не менялись.

## Парный протокол

[Нативный Eval](http://127.0.0.1:4174/evals/experiments/experiment-e382f1650d96b30b07efdd49f536e4ad/overview):
два знакомых авторских приложения × три повтора × два варианта = 12 Audit,
72 фиксированных утверждения, 36 исходно ожидаемых дочерних Runs.
Concurrency зафиксирована на четырёх Eval members, wall budget — 18 000 000 ms.
Все исходные участники и attempts остаются в знаменателе.

Control — eval-only `eval-source-checklist-control@1`, проверяющая closure
которого полностью совпадает с `source-checklist@4`. Он принимает документы
на границе Audit, но не передаёт их Worker. Это необходимо потому, что native
Eval передаёт все inputs case обоим вариантам. Равенство старому профилю
проверяется каталоговым тестом; реальные child Run inputs проверяются отдельно.
Candidate — опубликованный `source-checklist@5`.

Обеим веткам передаются одинаковые source ZIP, checklist и одиночный точный
OpenAPI. Политика отсутствует в ZIP, а private oracle не передавался исполнителям.
Формальная серия использует singleton: native Eval копирует байты материалов
в отдельный execution Project, но не переписывает вложенные project refs набора.
Проверка material-set проводится отдельным обычным smoke Audit и процессным тестом.
Это ограничение Eval не обходится ослаблением авторизации.

Сохранена явно закреплённая исходным профилем `audit_completion_worker@1`:
GLM 5.3 Flash, 4096 output tokens, 16 model calls, 32 tool calls,
25 000 000 total tokens и temperature 0.6. Первоначальное предположение, что
глобальный выбор Qwen применится к этим профилям, опровергнуто первым smoke Run:
глобальная role policy имеет revision2, а замена canonical role требует
той же ревизии. Поэтому закреплённый revision1 остался прежним. Глобальные настройки demo не менялись.
Native readiness подтверждает равенство
source/tasks/scorers/models/sampling/tools/execution/runtime-config/audit-interaction;
различаются instructions и audit-execution. Provider model revision и Runtime
build не имеют native observed pin, поэтому конфигурационный digest не выдаётся
за доказательство неизменности весов провайдера.

Оцениваются отдельно ошибки в исходниках, работающие контроли, зависящая от
документа политика и неизвестные production-предпосылки. Корректный inconclusive
без политики не считается ошибкой. Дополнительный обоснованный вывод с политикой —
отдельная метрика. Количество Findings не заменяет качество; дубли считаются
внутри Audit, а не между независимыми повторами.

Это разбор агента, не authenticated human-review@1. Native human scores и
вердикты будут сохранены без подмены. Проверка не измеряет discovery recall,
не является held-out benchmark и не разделяет вклад текста инструкций и документа.

## Доставка и проверки

Новые конфиги проверены текущим бинарником demo с существующим managed catalog.
Выдача новых Runs временно приостановлена; уже запущенные чужие проверки завершились
до перезапуска. Тот же Server и те же локальные Runtime invocations перезапущены, очередь
возобновлена. Модель, настройки scheduler/debug, существующие identities и бизнес-данные
сохранены; миграций не было.

[Детерминированные проверки](../../tasks/evidence/v537-001-verification-20261209.json):
каталог, fixture tests, `make test-config`, весь untagged e2e package, процессный
material-set root, полный ArtifactStore, отрицательные real-PostgreSQL material-set
сценарии и `make lint` прошли. ArtifactStore: 256 passed, два объявленных heavy-I/O
skips; они не считаются покрытием. Процессный root: пять passed, ноль skips.
Он подтверждает чтение исходной выбранной ревизии после изменения current документа.

[Закреплённые условия и публикация](../../tasks/evidence/v537-001-dispatch-20261209.json).

## Предварительная проба

[Сохранённая проба](../../tasks/evidence/v537-001-smoke-20261209.json).
Отдельный smoke Audit `audit_67ee2971d3b3798c9336bdba0316cc98` завершён:
две проверки, три дочерних Runs — два `worker_output_limit_exceeded`, затем
один успешный. Все три получили и прочитали точный член material-set.
Доставлены 18/18 model spans и 34/34 Worker tool spans, потерь нет.
Расходы пробы отдельно от формальной серии: 427 706 токенов, USD 0.04086926,
reported/complete.

Смысловая проверка пробы выявила инверсию verdict: rationale правильно описывает
отсутствие запрета self-approval вопреки OpenAPI, но положительное утверждение
«approval enforces policy» получило `supported` вместо `refuted`. Проверка
изоляции организаций верна. Успешный Run не означает правильных двух суждений.
Проба не входит в формальные 72 утверждения; протокол после неё не подстраивался.
Уточнено только ошибочное предварительное предположение о применении model defaults.

## Результаты

Формальная серия запущена 2026-12-09 16:10 UTC. Результаты ещё собираются.

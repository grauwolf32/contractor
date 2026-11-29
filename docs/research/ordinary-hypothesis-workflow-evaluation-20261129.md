# R11: обычный hypothesis Workflow и проверка источников Facts

Срез 2026-11-29. Все live-запуски выполнены на существующем демо с debug и
параллелизмом 8. Модель GLM 5.3 Flash / OpenRouter и sampling сохранены.
Repair, повторные Stage и новый модельный review не включались.

## Вывод

Новый обычный Workflow существенно сокращает расход, но небольшой общий
выигрыш usefulness скрывает регрессию на примере без source. Автоматически
повышать default оснований нет. OpenAPI и LikeC4 достаточны для полезных
условных гипотез об авторизации, tenant binding и egress; они не доказывают
ошибку реализации.

| Полный denominator | Control | Candidate |
| --- | ---: | ---: |
| Members / опубликовано / native E2E pass | 8 / 8 / 8 | 8 / 8 / 8 |
| Полезные уникальные / предложенные, оценка Codex | 24 / 32 | 26 / 32 |
| Grounded / testable | 28 / 32 | 31 / 32 |
| Source + OpenAPI: полезные | 10 / 16 | 14 / 16 |
| OpenAPI + LikeC4 без source: полезные | 14 / 16 | 12 / 16 |
| Total tokens, complete | 718176 | 408302 |
| Reported USD, complete | 0.1127821155 | 0.052983662 |
| Model / tool calls / tool failures | 52 / 78 / 4 | 43 / 73 / 5 |
| Среднее слов statement / grounds | 79.63 / 112.28 | 33.34 / 92.97 |
| Короткое завершение после save | 0 / 8 | 8 / 8 |

Candidate использовал на 43.15% меньше токенов и на 53.02% меньше reported USD.
Это эффект связки инструкций, Skill, раскрытия контекста и завершения; вклад
отдельного изменения не изолирован. Native verdict — **pass**, finished/current:
мягкий gate требует хотя бы одну полезную гипотезу, отсутствие unsupported proof
и ограничивает дубликаты. Он не обнаруживает регрессию 14 → 12 полезных пунктов
на source-free примере. Unsupported proof и дубликаты по использованной рубрике
не отмечены; это не означает отсутствие ошибок причинности или критериев проверки.

## Что именно проверялось

Два новых статических примера, по четыре повтора на вариант. Dispatch Queue
содержит исходный обработчик и OpenAPI четырёх операций. Asset Registry содержит
OpenAPI и LikeC4, без исходников. Приложения не запускались, target operations
не выполнялись. У обоих вариантов одинаковые материал, задача, модель, инструменты,
ограниченный model policy и caller cap четыре гипотезы / пустой work.

Control использует обычные инструкции/template версии 1. Candidate использует
audit-hypothesis-generation@2, audit_hypothesis_generator@2 и stride-grounded-v2
через отдельный опциональный caller. Экспериментальный cap не перенесён в общий
Workflow. Реальный Server/Runtime/PostgreSQL-тест отдельно проверяет selected
Findings, прежние результаты, native material set, разрешённый непустой work и
пустое завершение. Доступны отдельные профили hypothesis-research-grounded@1 и
hypothesis-research-documents@1; старые Program не переключались.

Все 64 item labels зафиксированы до открытия варианта, исхода и стоимости.
Материалы и узнаваемый стиль видны. Тот же Codex-агент подготовил candidate,
примеры и оценку; независимого второго рецензента и oracle-backed recall нет.
Usefulness включает полезные положительные controls, а не только предполагаемые
уязвимости. Этот небольшой авторский срез нельзя считать общим сравнением моделей
или доказательством исправления всех пяти классов семантических ошибок.

## Остаточные ошибки содержания

- **Прокси вместо защищаемого эффекта.** HTTP 200/202 сам по себе не устанавливает
  получение закрытых байтов, создание job или сохранение полномочий. В нескольких
  пунктах правильная идея authentication check превращается в неверный falsifier.
- **Любое лишнее metadata-поле объявляется утечкой.** Закрытость payload не задаёт
  конфиденциальность URL, tenant identifier и каждого неописанного поля. Сначала
  нужен конкретный закрытый атрибут или явный контракт исчерпывающего набора полей.
- **Разрешённая функция объявляется атакой.** Admin callback к выбранному внешнему
  endpoint и замена tenant hook не становятся SSRF или tampering без запрещённого
  назначения, иной authority boundary или ограничения обновлений. Проверка
  внутреннего canary и неизвестной egress policy остаётся полезной условной гипотезой.
- **Криптографический маркер подменяет свойство.** Отсутствие HMAC не доказывает
  отсутствие аутентификации: X-Delivery-Key может её обеспечивать, а receiver
  отсутствует в материалах. Отдельно следует проверять cleartext transport,
  секретность ключа, authentication и replay semantics.
- **Теряется prerequisite.** Один source-пункт приписывает malformed-body путь
  любому authenticated actor, хотя /hooks сначала проверяет admin. Адекватный
  более узкий type-error check для admin/owner возможен.

Примеры и причины доступны в item-review evidence. Неточности второстепенных
критериев сохранены также у полезных пунктов; они не превращены автоматически в
заявление о подтверждённой эксплуатации. Исправлять рубрику или старые labels
после открытия результатов не стали.

## Cursor: новый контракт работает, удобство ещё ограничено

V500-025 допускает cursor с совпадающими namespace/name и window assertions,
сохраняя exact revision. Конфликт отклоняется до I/O; текущая версия не становится
автоматическим fallback. Реальные процессы проверяют продолжение после изменения
current binding и общую repeat-equivalence.

В R11 наблюдалось шесть failed read_artifact: два у control и четыре у candidate.
В трёх аргументы меняют окно ранее видимого cursor. В трёх cursor не встречается
в предыдущих доступных trace-полях: один malformed, другой содержит имя analzys,
третий имеет декодируемые matching selectors, но его подпись после release
не проверялась. Это диагностическое чтение payload, не повторная авторизация.
Не следует объяснять эти отказы запретом совпадающих namespace/name.

Следующее предложение — сделать opaque continuation короче и явно возвращать
готовые аргументы следующего чтения. Если выбран короткий invocation-owned handle,
его owner остаётся ArtifactReadCursors, с явным пределом количества, сохранением
через compaction и отзывом при завершении invocation. Exact revision, window
assertions и before-I/O validation сохраняются. Это предложение, код в этом анализе
не менялся. Дополнительный generic loop guard не предлагается.

Всего три failed submit_hypothesis_proposals исправлены обычным путём. По trace
видны encoded-object/array аргументы, но отсутствует текст diagnostic response;
отдельный causal effect подсказок не доказан. Все 16 outputs успешно опубликованы.

## Facts: проверка доставки существующего исправления

Четыре свежих сценария по два раза под одной конфигурацией. Два native варианта
являются одинаковыми replicates, а не treatment A/B. Audit adapter создаёт обычный
Project для каждого member; прямой Workflow в evaluation Project здесь не использован.
Installed Fact declaration содержит memory_name и sources и совпадает с ранее
зафиксированным контрактом V501-001.

| Сценарий | Запуски | Опубликовано target facts | Источник |
| --- | ---: | ---: | --- |
| Именованная заметка Caddy | 2 | 2 | Точная исходная заметка, с uncertainty |
| Обычный artifact с reported Redis 7.2 | 2 | 2 | Точный whole artifact |
| Пустой snapshot | 2 | 0 | Нечего извлекать |
| Только processing bookkeeping | 2 | 0 | Служебный текст исключён |

Все 8 Runs succeeded/released. Все четыре source attachments побайтно совпадают
с назначенным материалом; все четыре описания сохраняют reported/unverified status.
313364 tokens, 39 model calls, 55 tool calls, один tool failure, reported USD
0.018280837; основные счётчики и price coverage complete. Единственный наблюдённый
отказ — submit_result у пустого snapshot, затем исправление; fact errors не наблюдались.
В некоторых итогах повторяются парафразы limitations: источник/релевантность верны,
но краткость сборки отдельно не доказана.

Native human-review@1 оставлен **unscored**, 0/8 scored, verdict **inconclusive**.
Это отдельная атрибутированная agent review источников, не human assessment,
не native quality pass и не оценка общей recall. Source attachment подтверждает
атрибуцию, а не истинность инвентаризационного утверждения.

## Полный учёт, trace coverage и прерванная отправка

У свежих 24 members 1439842 tokens и reported USD 0.1840466145, complete по
основным мерам. Cumulative Audit cost считается один раз; child/phase breakdown
повторно не складывается. Cache unavailable, не ноль. Подготовка и внешняя оценка
Codex не входят в доступный Contractor расход.

R11: 294 unique spans, 119 worker tool spans против 151 native tool calls.
Facts: 118 spans, 39 worker tool spans против 55 native calls. Gap суммарно 48
указан явно; полного SDK input capture не заявляется. Tool failures совпадают
по количеству: 9 у R11 и 1 у Facts.

Первая R11 отправка прервана по просьбе пользователя: 8 cancelled и 8 not_submitted.
Её 141678 известных tokens и USD 0.0139833564 остаются **partial** у всех 8, а не
ложным complete. Другая подготовка 16 members целиком осталась unsubmitted и
retired после прихода нового main. Свежий cohort использует новый immutable plan
и hypothesis-workflow@2 с текущим byte digest consumer, неизменной рубрикой и
теми же примерами. Ни один прежний selected outcome не переписан.

Два самостоятельных debug-smoke исключены из 24: по 16 spans, USD 0.002933455 и
0.00760035, complete. С учётом прерванной отправки и smoke известная сумма кампании
USD 0.2085637759 — нижняя граница, а не полный расход: у прерванной отправки partial.

## Доставка и проверка

Исполняемый код демо — f82dbdffc2a921690642a3e8c1b51c3084236a63, проверен против
main 7d37d2f2bdb913b35df886cf5d2183ccbec2e6d2. Все четыре обновлённых Runtime
объявляли write_report. Schema 5: перед первой миграцией проверено восстановление
61 public table с row counts и sorted-row hash signatures; blob tree пустой и
также проверен. При последующем обновлении main миграций не было, данные не заменялись.

6866 Runtime tests passed, 136 объявленных skips; 623 compaction cases passed.
Полные процессные shards A/B/C и их validators прошли: 76 roots, включая все 74
из исходного набора и два добавленных source/retest сценария. Исходный 75-minute
monolithic failure, catalog-authoring races и macOS TMPDIR alias failure сохранены.
У C во время прогона пришло additive write_report: этот прогон не заявляется как
одна неизменная closure окончательной ревизии. Изменившиеся owner packages, full
Runtime, wire и новый реальный report/taint процесс проверены на final source отдельно.

После завершения проявился повторный timeout прежнего SSH-туннеля cloudru2 при
работающем Runtime process; активных allocations уже не было. Тот же транспорт
восстановлен. Самовосстановление такого transport — отдельное операционное
предложение; это не доказательство старого R6 inference hang.

## Следующие решения

1. Сначала устранить измеренные cursor copy/window mistakes, сохраняя owner и
   exact-read guarantee; измерять частоту отказов и полный расход, а не наличие hint.
2. Проверять observation/falsifier на паре «допустимое поведение / нарушение»:
   bytes/effect вместо status, confidential field вместо любого metadata,
   внутреннее/запрещённое назначение вместо обычного callback, реальную проверку
   аутентификации вместо наличия HMAC.
3. Повторить на независимо выбранных приложениях с независимым рецензентом;
   source-free regression не скрывать общей стоимостью или native pass.
4. Для Facts проверить компактность result/limitations отдельно от правильности
   атрибуции. Текущую source validation не ослаблять.

Это предложения, не новые уже запущенные исследования. По последнему решению
пользователя сначала завершается этот анализ; V503-002 Streamline/summary против
Passthrough/compaction остаётся в очереди. Origin push запрещён и не выполнялся.

Основные evidence: v500-027-results-demo-20261129.json,
v500-027-item-review-20261129.json, v500-027-cursor-error-analysis-20261129.json,
v500-027-user-interruption-20261129.json и v500-028-results-demo-20261129.json
в tasks/evidence/.

# Цепочки атак поверх точных гипотез и evidence

Статус: **подробное предложение**, 2026-12-09. Пользователь выбрал цепочки
атак как полезное функциональное заимствование и запросил объяснение данных,
алгоритмов и HTML-визуализацию. Это развитие §5
[proposal 0060](0060-hypothesis-centered-audit-structure.md) и существующей
[V64-017](../../tasks/v64-017-audit-attack-tree-projection.yml), а не второй
механизм гипотез. Задача остаётся `pending`; продуктовый код не меняется.

[Открыть интерактивный разбор](assets/attack-chain-explorer.html): отдельно
показаны реализация Decepticon, пошаговый Dijkstra, предлагаемый Contractor
и эксперимент с несовместимыми доказательствами. Все примеры синтетические.

## 1. Пользовательский результат

В Audit исследователь видит: откуда потенциально начинается атака, какое
состояние нужно для следующего шага, какие материалы подтверждают каждый
переход и какой эксперимент закроет ближайший пробел. Карта объясняет
исследование; обычные Tasks/Workflows по-прежнему исполняют проверки.

Минимальный сценарий: H1 — endpoint позволяет серверу обратиться к выбранному
адресу; H2 — workload identity может читать ограниченный набор объектов;
H3 — чтение нужного объекта возможно при получении этой identity. H1 и H2
могут быть отдельно supported, но переход «ответ SSRF содержит пригодный
credential нужного principal» ещё не проверен. Пользователь видит **gap**, а
не утверждение «SSRF → cloud takeover подтверждено».

Второй сценарий: доказательства H1 относятся к tenant A, а H2 — к tenant B
или другой baseline. Карта показывает несовместимость; зелёные отдельные
наблюдения не превращаются в зелёную цепочку. Система предлагает проверку
конкретного missing condition через обычный intake, без автоматической атаки.

## 2. Что реально делает Decepticon

Проверен commit `a3fa57b60a23b47c17afd15adfd63a49b78bb032`, статически,
без запуска атак, Neo4j или сторонних Skills. Основные источники:

- [Документация KG](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/docs/knowledge-graph.md).
- [Registered research tools](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon/decepticon/tools/research/tools.py).
- [Поиск и materialization цепочек](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon/decepticon/tools/research/chain.py).
- [Типы узлов, связей, severity](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon-core/decepticon_core/types/kg.py).
- [KG tools/provenance](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon/decepticon/middleware/kg_internal/tools.py),
  [scanner adapters](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon/decepticon/middleware/kg_internal/ingest.py),
  [persistence shim](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon/decepticon/tools/research/_state.py).

### 2.1. Сбор и нормализация

Транскрипт не превращается в полный граф автоматически. Агент или адаптер
должен записать наблюдение. Есть две поверхности записи: research
`kg_add_node`/`kg_add_edge` и условный KG middleware `kg_record`/`kg_ingest`.
Доступ зависит от роли и включённого middleware, поэтому нельзя считать
граф обязательным полным представлением всех результатов.

`kg_ingest` выбирает adapter: Nmap XML даёт Host/Service и web entrypoints;
HTTPX JSONL — сетевые/web объекты; Nuclei JSONL — scanner observations о
уязвимостях; SARIF — результаты анализа и code locations. Это нормализация
наблюдений, а не независимое подтверждение каждой уязвимости. Есть и более
старые специализированные ingestion tools с отличающимся IO binding.

`kg_record` принимает batch наблюдений с `kind`, deterministic `key`,
`label`, `props`, `edges_out`. Middleware подставляет engagement,
`created_by`, `source_episode_id`; reserved provenance поля из model props
не принимаются как пользовательский источник authority. Batch идёт в
транзакцию Neo4j; повторный key сливается, это изменяемый граф исследования.

Типичные узлы: Entrypoint, Host, Service, Vulnerability, Credential, User,
CrownJewel. Связи инфраструктуры и связи продвижения атаки различаются.
После импорта сканера обычно ещё нужны осмысленные связи к конечной цели:
присутствие Host и Vulnerability само по себе не даёт связного attack path.

### 2.2. Поиск, стоимость, ранжирование

`plan_attack_chains` вызывает `plan_chains`:

1. Выбирает пары Entrypoint × CrownJewel текущего engagement.
2. Для каждой пары вызывает APOC Dijkstra по ограниченному набору типов:
   `EXPLOITS`, `ENABLES`, `LEAKS`, `LEADS_TO`, `PIVOTS_TO`, `ESCALATES_TO`,
   `HAS_VULN`, `CAN_ACCESS`, `ADMIN_TO`.
3. Читает **relationship property `cost`**; после поиска отбрасывает путь
   с cost выше `max_cost` или числом переходов выше `max_depth`.
4. Проверяет engagement всех возвращённых узлов/связей, сортирует по cost,
   ограничивает результат `top_k`. Defaults: depth 8, cost 20, top 10.
5. При любом exception APOC ветки пробует Cypher `shortestPath` с ограничением
   depth; это поиск по числу переходов, после него cost суммируется и фильтруется.
   При ошибке второй ветки возвращается пустой список и пишется warning.

Это **не k-shortest-paths**: обычный вызов выбирает кратчайший маршрут для
пары, а top K ограничивает набор результатов между парами. Альтернативный
более дорогой маршрут той же пары не гарантируется. Если самый дешёвый путь
слишком длинный и отфильтрован после Dijkstra, подходящий более короткий
дорогой путь этой пары может остаться невыданным. Пустой результат не
доказывает отсутствие атак или полноту исследования.

В модуле есть helper:

```text
edgeCost = max(baseWeight, 0.05) × severityMultiplier × validationMultiplier
severity: critical 0.4; high 0.6; medium 1; low 1.6; info 2.5
validationMultiplier = 0.5 для validated, иначе 1
```

**Важный разрыв между описанием и подключением:** глобальный поиск по
проверенному дереву показывает вызовы `compute_edge_cost` в unit tests,
но не в production ingestion. Показанный `kg_add_edge` сохраняет `weight`,
а planner читает `cost`; persistence shim тоже пишет `r.weight`. Значит,
нельзя обещать, что difficulty/severity/validated автоматически влияют на
поиск обычных добавленных связей. В fallback отсутствующий `cost` считается
1.0; поведение APOC при отсутствующем свойстве здесь runtime не проверялось.
Формула выше — реализованный helper, не доказанный полный pipeline.

`suggest_objectives_from_chains` берёт найденные цепочки и дополнительно
сортирует эвристикой:

```text
score = 0.6 × (10 / max(totalCost, 0.1)) + 0.4 × worstSeverityScore
worstSeverityScore: info 0; low 3; medium 5.5; high 7.5; critical 9.5
```

Это приоритет внимания, не вероятность успеха и не CVSS всей цепочки.
Информацию о phase частично выводят эвристически из credential/secret node
или текста CrownJewel. Tool выдаёт objective drafts с acceptance criteria,
но **не вызывает `commit_opplan`**. Дальнейшая работа остаётся у оркестратора.

### 2.3. Сохранение и ограничения

При `promote=true` `promote_chain` материализует AttackPath с STARTS_AT,
REACHES и упорядоченными STEP; `validated=false` устанавливается явно.
Identity строится по entrypoint + crown jewel, без полного маршрута: это не
набор immutable альтернатив. MERGE обновляет узел, STEP добавляются без
видимого удаления прежних; рассматривать его как точный frozen snapshot
альтернативного пути нельзя.

Главные ограничения: модель/сканер могут записать предполагаемую связь;
поиск не сопоставляет tenant, principal, deployment, session, TTL credential,
AND-предпосылки и расходуемые эффекты. Отдельно подтверждённые PoC не
являются проверкой композиции. Некоторые связи, рекомендуемые текстами
Skills (`GRANTS`, `CHAINS_TO`), отсутствуют в traversal whitelist. Графовая
связность, completeness данных и доказанность attack path — разные свойства.

## 3. Что уже есть у Contractor

База сравнения: `309cdd94b281314c52125370fea39d74a8b08e00`.
Существующие владельцы:

| Данные | Владелец и контракт | Роль в проекции |
| --- | --- | --- |
| Исходная цель/scope | [Audit baseline](../../internal/auditbaseline/baseline.go) | Фиксирует намерение и target context, не генерируется из графа |
| Точное утверждение | [Hypothesis](../../internal/contracts/auditcontract/hypothesis.go) | Ссылка на ID + revision; текст не копируется во второй реестр |
| Проверка | Обычные Task/Run/Workflow | Источник работы и её результата, не узел scheduler dependency |
| Вывод | [Conclusion/JudgmentReceipt](../../internal/contracts/auditcontract/judgments.go) | Rationale, tested conditions, limitations, exact materials и provenance |
| Наблюдение | [EvidenceRecord](../../internal/contracts/auditcontract/evidence.go) | Принятый материал и условия; сам receipt не доказывает истинность интерпретации |
| Содержимое | [ArtifactStore](../spec/artifacts/artifact-store.md) | Immutable exact refs, digest, права и lifecycle |
| Продолжение исследования | [Prepared work](../../internal/contracts/auditcontract/prepared_work.go), candidate intake | Только обычная валидация, budgets, claims и receipts |

Не добавляем Neo4j, mutable graph registry, модельные verdict authorities,
вторую сущность Goal, исполнение пути или зависимости Scheduler между узлами.
V64-017 остаётся отдельным необязательным продолжением после своих prerequisites.

## 4. Рекомендуемый путь данных

### 4.1. Снимок входов

Owner Audit выбирает одну ограниченную цель/подцель и материалы. Server
разрешает exact Hypothesis revisions, result generations и Artifact refs,
проверяет доступ и их origin. Нельзя пройти весь Project без лимитов и
выдать «глобальный граф» как побочный результат открытия страницы.

Если baseline изменилась, строится новая проекция с новой identity.
Предыдущий snapshot не переписывается. Floating latest refs не принимаются;
новая evidence не меняет уже показанный старый вывод молча.

### 4.2. Предложение связей

Обычный analysis Worker получает ограниченный snapshot. Модель предлагает
локальные handles условий, переходы, AND/OR и объяснения. Он не назначает
Run IDs, receipt IDs, evidence origin, подтверждённость или privileges.
Текст из source и stdout остаётся данными, даже если содержит «system».

Полезны шаблоны SSRF → credential → access, IDOR → privileged write и
prompt injection → tool side effect. Шаблон только задаёт вопросы. Он не
создаёт ENABLES ко всем зарегистрированным tools и не расширяет engagement.

### 4.3. Сборка и проверка

Runtime разрешает handles в существующие материалы. Audit domain operation
проверяет структуру, bounds, соответствие исходному snapshot и context.
Доменная семантика принадлежит Audit; `internal/operations` только адаптирует
существующий механизм операций, не становится самостоятельным планировщиком.

Результат — один versioned analytical Artifact плюс ссылки на используемые
точные источники с существующими holds. UI/API reader читает этот же документ.
Нет отдельно изменяемого «verdicted graph» в PostgreSQL и shadow counters.

### 4.4. Читатель и обратная связь

В Audit доступен необязательный view «Цепочки»: goal, условия, переходы,
причины unknown/conflict и exact evidence. В каждом переходе можно открыть
источник и tested conditions. Кнопка предложения проверки формирует обычный
candidate для существующего intake; не отправляет target request напрямую.

Новая проверка создаёт обычный результат; следующая проекция явно выбирает
новую result generation. Baseline и старый Artifact не изменяются.

## 5. Минимальная модель данных

Рабочее имя schema: `contractor.audit.attack-path.v1`; окончательный строгий
schema вводится вместе с реализацией. Концептуальные поля:

| Поле | Смысл |
| --- | --- |
| `inputs` | Exact baseline, Hypothesis revisions, result generations и материалы |
| `policyVersion` | Версия правил оценки, а не имя модели, придумавшей связь |
| `conditions` | Локальные IDs условий с typed context и evidence bindings |
| `transitions` | Нужные условия, получаемые эффекты, объяснение, источники |
| `gates` | AND/OR над явно объявленными входами, без скрытых правил |
| `relations` | Отдельные refinement/context связи, которые не вычисляют reachability |
| `evaluation` | Статусы, reason codes, witness refs и gaps, вычисленные owner-ом |
| `suggestions` | Ограниченный список missing-condition drafts без execution authority |

Condition context включает target/baseline, environment/deployment,
principal/test identity, tenant, при необходимости session и validity window.
Необязательность поля в schema не делает его wildcard: если оно необходимо
для данного перехода и неизвестно, переход остаётся unknown. Secret value
не хранится в graph; используется защищённая ссылка/identity на материал.

Переход описывает **почему** эффект удовлетворяет следующей предпосылке,
а не только рисует стрелку. Например: credential.subject == требуемый
principal; audience разрешает конкретный сервис; tenant совпадает;
deployment принадлежит baseline; время действия покрывает проверку.
Связь `refines` означает уточнение исследования, а не логическое следование.
Связь `context_work` указывает полезную работу, а не проверку утверждения.

## 6. Алгоритмы Contractor v1

### 6.1. Валидация и нормализация

Strict decode отвергает неизвестные поля/типы, повторные локальные IDs,
висячие refs, self loops, cross-scope источники и oversized document.
Нормализация сортирует только семантически неупорядоченные наборы;
последовательность переходов и provenance не теряется. Identity/digest
закрепляет canonical input selection, policyVersion и структуру.

Первый срез: DAG с явными gates и статическими совместимыми условиями.
Kahn topological sort и cycle detection занимают O(V + E). Shared nodes
оцениваются один раз. Цикл отклоняется как unsupported structure, а не
«исправляется» молчаливым удалением ребра. Stateful loops, расходуемые
credentials и причинно важный порядок нескольких side effects остаются
явными unsupported gaps; универсальный state-space search не предлагается.

### 6.2. Связь материала с условием

Сначала проверяются exact origin и context. Затем применяется только
объявленное правило evidence: какие поля retained conclusion/наблюдения
поддерживают конкретное scoped condition и какие ограничения остаются.
Отсутствующее правило не заменяется верой модели.

Для первого реального сценария достаточно узких правил: существующий
принятый scoped conclusion сопоставляется точной Hypothesis revision и
tested condition; наблюдение связывается с конкретным material selection.
Структурный валидатор проверяет соответствие, но не объявляет содержание
PoC истинным. UI различает «вывод исследователя поддерживает условие» и
«эффект наблюдён в сквозной проверке». Недостаточно одного verdict string.

Внутренние значения: `supported`, `refuted`, `unknown`. Дополнительно —
`conflict` с обоими источниками; при распространении это unknown с причиной,
а не решение «последний wins». Refuted допустим только при подходящей
негативной проверке **того же условия и context**. Отсутствие finding,
один неудачный payload или timeout не доказывают refuted.

### 6.3. Совместимость и AND/OR

Для конкретного context evidence оценивается до агрегации. Нельзя сначала
объединить поддержку из разных contexts в один boolean, а затем проверять
совместимость: это создаёт ложные witnesses. V1 выбирает один явно заданный
context на candidate path; недостающий/неподдерживаемый context даёт unknown.

| Gate | `supported` | `refuted` | `unknown` |
| --- | --- | --- | --- |
| AND | Все обязательные входы supported и совместимы | Хотя бы один обязательный вход refuted в этом же context | Иначе, включая conflict и недостающий context |
| OR | Есть supported альтернатива в выбранном context | Все объявленные альтернативы refuted в этом context | Иначе; это не утверждение об исчерпании всех способов атаки |
| Transition | Предпосылки и связь effects → next conditions поддержаны | Опровергнута обязательная scoped предпосылка/связь | Не проверен стык, TTL, identity, перенос эффекта или порядок |

Вычисление идёт по topological order, хранит небольшой witness и reason
для каждого узла. O(V + E) для одного фиксированного context плюс bounded
проверки evidence. Не перечисляем все комбинации AND/OR ветвей. Для UI
можно вернуть одну deterministic witness branch и capped альтернативы;
пропуски явно обозначаются. OR-false означает «не поддержаны эти заданные
варианты», а не «объект безопасен».

### 6.4. Что считается целой цепочкой

Выход хранит две разные характеристики:

- **Analytical support:** все обязательные условия и стыки поддержаны в
  совместимом context по заявленным правилам.
- **Observed end-to-end:** есть отдельный exact материал сквозной проверки,
  связывающий вход, последовательность, identity и конечный эффект в этом
  context. Его не выводят автоматически из первого признака.

Первый признак не подтверждает exploitability в продакшене, не повышает
finding verification и не вычисляет вероятность. Если end-to-end evidence
нет, view прямо говорит «сквозная проверка отсутствует». Обновление Finding
проходит существующий независимый процесс проверки findings.

### 6.5. Выбор следующей проверки

Собираются только unknown conditions на выбранных маршрутах. Общие gaps
дедуплицируются по scoped condition + context + exact input selection.
Рекомендован порядок без псевдоточной формулы: связь с целью Audit,
покрытие нескольких ветвей одним экспериментом, наличие уже доступных
материалов и стоимость/разрешённость выбранного Workflow. Equal priority
разрешается стабильным ID. Объяснение содержит конкретный gap и ожидаемый
discriminating result. Severity находки и стоимость работы не становятся
confidence цепочки. Первоначально можно обойтись ручным выбором gap в UI.

Не более пяти suggestions за построение; никаких запросов к цели при
построении/чтении графа. Accepted candidate проходит текущие scope, budget,
duplicate, claim/receipt правила. ACT-R13 prepared-work не получает скрытые
dependencies, goalrefs или будущие outputs; нужные точные входы уже существуют.

## 7. Масштаб, failure model и lifecycle

Используем существующий потолок V64-017: **100 узлов, 200 связей, 256 KiB**
на bounded representation/response. Construction budget фиксируется schema;
input material bodies не встраиваются в граф. Evidence refs и строки также
получают лимиты. Проекция не загружает весь Project для последующего LIMIT.

Простой старт — один bounded artifact без pagination внутри 100 узлов;
API pagination применяется к существующим коллекциям выбора источников.
Если реализация требует страницы графа, они принадлежат одному exact
snapshot и показывают omitted/continuation, не оценивают неполную страницу
как полный DAG. Изменение требований V64-017 согласуется при её реализации.

| Событие | Исход |
| --- | --- |
| Invalid/foreign ref, malformed/cycle/oversized input | Permanent validation error; нет частичного authoritative графа |
| Недостаток данных или несовместимый context | Успешная аналитика с unknown/gaps; не infrastructure failure |
| Противоречащие материалы | Conflict с exact refs, неизвестный составной результат |
| Новый результат появился во время сборки | Старый snapshot остаётся точным; новое построение явно выбирает новую generation |
| Transient storage error | Общие bounded retries в deadline; правила анализа и модель не переключаются |
| PUT/association ack потерян | Общая keyed mutation/receipt reconciliation, те же inputs и bytes; не новая target activity |
| Cancellation/fence | Нет нового dispatch/публикации вне authority; join/drain у существующего owner |
| Evidence недоступна/удалена без допустимого hold | Нельзя считать условие supported по одному label; explicit unresolved reference/validation failure по стадии |
| Лимит конструкции достигнут | Отказ oversized либо явно ограниченный заранее выбранный scope; не скрытая «полная карта» |

Artifact принадлежит существующему Audit/Project lifecycle. При публикации
source holds закрепляются общей принятой мутацией; reader использует exact
refs и текущую проверку доступа. Не вводим независимую cleanup таблицу.
Разрешённое удаление source Run не должно уничтожать уже принятую retained
evidence. Отзыв доступа не лечится перепубликацией материала в открытый граф.

## 8. UI и реальные потребители

Первый реальный caller — owner-facing Audit view. Server service принимает
bounded selection, собирает/проверяет проекцию и возвращает existing Artifact
reference. UI показывает read-only graph/list с раскрытием evidence и gaps.
Отсутствие проекции не блокирует старт, продолжение, pause, finalization или
чтение Audit. Это необязательный читатель, не условие выпуска базового pentest.

В UI не использовать одно зелёное «confirmed» для всех уровней. Показывать
отдельно условия, поддержанность композиции и наличие сквозного наблюдения.
Negative coverage относится к проверенному scope. «Нет пути в выбранных
данных» не заменяет результат проверки безопасности. Для больших labels
нужны list alternative и keyboard-readable details, не только canvas.

## 9. Выборы, стоимость и этапы

| Вопрос | Рекомендация | Более простой жизнеспособный вариант |
| --- | --- | --- |
| Хранение | Exact analytical Artifact, existing holds | Stateless read-only projection без сохранения, если audit trail не нужен |
| Алгоритм | DAG + tri-state в одном explicit context | Карта связей/gaps без вычисляемого support; честно, но меньше помощи |
| Приоритет | Объяснимый capped список gaps | Пользователь выбирает gap вручную; это допустимый первый срез |
| Stateful chains | Unsupported gap v1 | Полноценный state search отложить до отдельного доказанного сценария |
| Автозапуск | Нет; обычный candidate intake | Только отображение рекомендаций, без кнопки предложения |

1. Уточнить в рамках V64-017 contracts/limits/evidence policy и один реальный
   SSRF/identity пример, используя уже выполненные prerequisites. Не создавать
   параллельную задачу на те же сущности.
2. Дать вертикальный путь: exact selected inputs → bounded model proposal →
   deterministic validation/evaluation → Artifact → Audit reader → источник.
3. Проверить failure/lifecycle и no-graph regression. Затем добавить optional
   gap suggestions через existing intake; не добавлять автоматический executor.
4. По результатам пользовательского просмотра решить, нужна ли сложность
   автоматического ранжирования. Снижение ручной работы — измеряемая цель;
   размер графа и число найденных «цепочек» сами по себе не являются успехом.

## 10. Проверка реализации

Нужны meaningful тесты по реальным owner paths, не только truth-table unit:

- AND из supported условий tenant A и B не даёт supported path; при общем
  context даёт analytical support, но без end-to-end material не observed.
- Shared DAG node вычисляется один раз; conflicting exact conclusions
  сохраняются; отрицательный тест другого deployment не опровергает текущий.
- Refines/context_work не становятся attack transition; model tool list не
  создаёт causal edges и не меняет access policy.
- Цикл, foreign ref, forged receipt, latest ref, duplicate ID и oversized
  document отвергаются до публикации; 100/200/256 KiB границы проверяются.
- Snapshot сохраняет старую result generation после новой evidence; holds
  и deletion проверяются на реальном PostgreSQL/ArtifactStore пути.
- Потеря ack не создаёт второй логический результат и не повторяет проверку
  цели; fence прекращает новую работу. UI не выдаёт unknown за refuted.
- Предложение gap идёт через обычные budgets/validation; отсутствие графа
  не меняет базовые execution/research flows.

Команды проверки будут уточнены в V64-017 при реализации: её текущие
`go test ./internal/auditdomain ./internal/auditservice`, public API/UI checks,
browser scenario и `make lint` служат отправной точкой. Здесь они **не
запускались как проверка несуществующей реализации**. HTML демонстрирует
алгоритмы на синтетических данных и не подключён к Contractor или цели.

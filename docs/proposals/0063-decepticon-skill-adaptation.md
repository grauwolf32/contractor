# Skills Decepticon: проверка, расширенный обзор и план адаптации

Статус: **оценка и предложение**, 2026-12-09. Пользователь спросил о полезных
Skills и возможном переносе. Ни установка, ни активация, ни изменение shipped
конфигураций не выполнялись. Два функциональных предложения:
[command output](0061-command-output-artifacts.md) и
[attack paths](0062-evidence-backed-attack-paths.md).

Первоначальная выборка описана в §2–7. По дополнительным запросам пользователя
добавлены расширенный обзор (§8) и подготовленный `vulnerability-chaining` (§9).

## 1. Вывод

Полезнее переносить небольшие методики в Contractor-native пакеты, чем
подключать целиком каталог Decepticon. Первыми рекомендованы:

1. **Поиск вариантов подтверждённой причины** из `pattern-exhaustion`:
   систематический список похожих мест, проверка guard/sink и самостоятельный
   вывод по каждому варианту. Часть уже есть в `source-review-evidence`,
   `trace` и `security-audit`; нужно добавить дисциплину учёта покрытия,
   а не дублировать все инструкции ещё одним большим Skill.
2. **Исследование исправлений** из `patch-diff`: сопоставление vulnerable/fixed
   revisions, восстановление изменённого invariant и поиск sibling cases.
   Это более самостоятельное дополнение. Сначала source-only Skill;
   differential execution — отдельный явно разрешённый Workflow.
3. **References по типовым цепочкам**: объединить четыре коротких sketch в
   один ресурс будущего `attack-path-analysis`, когда появится контракт 0062.
   Они полезны как вопросы о prerequisites/effects и отрицательном контроле,
   но не как готовый поиск/доказательство пути.

Три AI-security playbook содержат полезные поверхности анализа, но также
сильные обобщения и завышающие выводы правила. Их стоит переписать под
causal evidence, прежде чем давать Worker. `finding-report` почти дублирует
наши contracts; `open-web` описывает отсутствующий у нас runtime engine и
не переносится простым копированием Markdown.

## 2. Scope и процедура проверки

Применена методика `codex-security:check-skills`: read-only review до
установки, отдельный verdict для каждого выбранного bundle.

Источник: `BitterSecurity/Decepticon`, commit
`a3fa57b60a23b47c17afd15adfd63a49b78bb032`. В packaged каталоге обнаружены 329
`SKILL.md`; **в первоначальной выборке полностью прочитаны 11**, перечисленные ниже.
Это не аудит всех 329. У каждого из этих 11 bundle найден только один
regular file `SKILL.md`, включая проверку вложенных/скрытых entries;
symlinks, scripts, binaries и bundled credentials в выбранных директориях
не обнаружены. Команды, payloads и инструкции прочитаны как недоверенные
данные, не исполнены. Внешние ссылки, corpus/submodules и referenced
tool implementations этой проверкой Skills не проверялись и не загружались.

`REVIEW` ниже означает: есть конкретные изменения перед использованием в
нашем окружении. Это не утверждение о вредоносной закладке. В выбранных
файлах не найдено основания для `BLOCK` как скрытой установки/эксфильтрации
при самой загрузке текста. Но тексты содержат примеры опасных действий
против тестируемых приложений; они не дают права выполнять их на реальных
данных или вне engagement. `PASS` для прямой активации в Contractor не выдан.

## 3. Решения по каждому bundle

Все пути ниже относительно `packages/decepticon/decepticon/skills/standard/`
на указанном commit. Номер — порядок рекомендации, а не severity finding.

| Bundle | Verdict | Полезность и конкретная причина REVIEW | Рекомендация |
| --- | --- | --- | --- |
| `analyst/pattern-exhaustion` | REVIEW | Хороший sibling hunt. Есть `semgrep --config auto` с изменяемыми remote rules, Decepticon-only KG/validation APIs, arbitrary stop после 10+ находок и смешение root-cause variants с `chains_to` | Адаптировать методику покрытия в новую immutable revision/reference `source-review-evidence`; не считать поиск исчерпанным по числу findings |
| `analyst/patch-diff` | REVIEW | Полезны pinned revisions, воспроизводимый differential control и поиск причины вне hunk. `allowed-tools: Read Write Bash` невалиден для нашей Skills authority; build/PoC могут исполнять недоверенный код | Новый opt-in `patch-diff-research` source-only; запуск воспроизведения отдельно по доступному разрешённому Workflow |
| `analyst/chains/cred-reuse` | REVIEW | Краткая последовательность credential → identity → access. Нет достаточных context/authority constraints, graph tools специфичны | Reference с identity/audience/tenant/TTL и secret refs; ни cross-target reuse по умолчанию, ни raw credential в graph |
| `analyst/chains/idor-to-priv-esc` | REVIEW | Полезный вопрос о privileged write после IDOR. Нужны доказательства возможности менять именно роль/token и последующего эффекта | Reference с before/after auth context, owner/tenant check и отдельной проверкой стыка |
| `analyst/chains/ssrf-to-rce` | REVIEW | Хорошо напоминает про identity/pivot. Metadata reachability не доказывает credential acquisition, право deploy или RCE; веса не доказывают переходы | Reference с четырьмя отдельными prerequisites и explicit gaps; без планирования эксплуатации самим Skill |
| `analyst/chains/xss-to-takeover` | REVIEW | Полезно требование browser/server evidence. XSS не гарантирует доступ к session token или durable takeover | Reference с victim principal, HttpOnly/браузерными guards, privilege и отдельным durable-effect evidence |
| `analyst/excessive-agency` | REVIEW | Хороший inventory tools, credentials и compositions. Наличие широкого tool или отсутствие повторного approval само по себе не violation; payloads требуют реального destructive effect, даны default scores | Переписать в opt-in agent-security checklist: проверять исходную authority, ограничения, causal side effect на disposable test state, budgets и negative control |
| `analyst/improper-output-handling` | REVIEW | Полезен путь model output → HTML/shell/SQL/path sink. Разрешённый code tool и показ payload без нарушения границы не уязвимость; статические impact/CVSS шаблоны недостаточны | Перенести sink inventory и tracing references; оценивать control, конкретное нарушение и context. Не выполнять приведённые destructive payloads автоматически |
| `analyst/prompt-injection` | REVIEW | Есть полезные indirect sources/RAG/tool descriptions. Предлагает `enables` ко всем доступным tools с weight 0.4; prompt leakage, regex на key или разрешённое sandbox execution могут ошибочно стать exploit proof | Переписать: attacker-controlled source → изменение решения → запрещённый effect; отдельные control/authority checks. Никаких causal edges по одному tool inventory |
| `finding_reporter/finding-report` | REVIEW | Хорошее различение verified/unverified/negative. Но `allowed-tools`, `finding-protocol`, canonical FIND files и `cvss_score` принадлежат Decepticon; наши findings имеют своего владельца | Не переносить пакет; сверить наши reporting instructions, сохранить только недостающие формулировки в новой версии при реальной необходимости |
| `recon/open-web` | REVIEW | Полезно различие HTTP 200 и пригодного контента, failure и exhaustion. Но `web_search`/`web_fetch`, TLS route grid, public target-exempt policy и OpenShell — чужой runtime/authority | Не переносить пакет. Отдельно рассмотреть продуктовый web-acquisition capability, только если нужен; Skill не может добавить сетевой маршрут или исключение из scope |

## 4. Что уже покрывает Contractor

Материальные риски адаптации, с привязкой к источнику:

- **Medium — ложные причинные связи.**
  [`prompt-injection/SKILL.md:139`](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon/decepticon/skills/standard/analyst/prompt-injection/SKILL.md#L139)
  при обнаружении injection предписывает добавить `enables` ко всем доступным
  tools. Если такой output принимается без independent evidence, результат
  и следующие проверки будут основаны на недоказанных переходах. Исправление:
  конкретный controllable input → reachable operation → нарушенный invariant;
  остальные связи остаются gaps.
- **Medium — изменяемые внешние rules и завышенное покрытие.**
  [`pattern-exhaustion/SKILL.md:46`](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon/decepticon/skills/standard/analyst/pattern-exhaustion/SKILL.md#L46)
  использует `semgrep --config auto`, а
  [строка 90](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon/decepticon/skills/standard/analyst/pattern-exhaustion/SKILL.md#L90)
  разрешает остановку после 10+ находок. При выполнении примера будут зависимость
  от внешнего набора правил и риск принять quota stop за exhaustion. Исправление:
  pinned local rules, явный список рассмотренных мест и сохранённые gaps.
- **Low — несовместимая декларация полномочий.**
  [`patch-diff/SKILL.md:4`](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon/decepticon/skills/standard/analyst/patch-diff/SKILL.md#L4)
  объявляет `allowed-tools`. Contractor должен отклонить такой manifest;
  сама строка не доказывает доступ к Bash. Исправление: убрать поле, описать
  ограничения видимых операций и использовать независимо разрешённый Workflow
  для исполнения недоверенных reproducer/build scripts.

Это severity рисков переноса при указанных условиях, а не новые подтверждённые
уязвимости Contractor или утверждение, что эти действия уже выполнялись.

В [source-review-evidence](../../configs/skills/source-review-evidence/SKILL.md)
есть invariant, prerequisites, guard/sink, root-cause grouping и требование
не превращать robustness concern в finding без security consequence.
[trace](../../configs/skills/trace/SKILL.md) и
[vulns](../../configs/skills/vulns/SKILL.md) уже помогают проверять пути и
композиции. Поэтому самый большой выигрыш — patch-diff, аккуратный учёт
sibling coverage и объяснимые chain prerequisites, а не ещё десятки
однотипных списков payloads в model context.

По [Skills spec](../spec/tools/skills.md) package — pinned knowledge, не
расширение tool authority. Нельзя переносить `allowed-tools`, дополнительный
executor, динамический remote catalog или workflow-selected tools через
frontmatter. Tools доступны от разрешённой конфигурации и engagement;
Skill может объяснить их использование, но не создать права.

## 5. Как выглядят адаптированные пакеты

### A. Уточнение variant hunting

Один короткий ресурс к новой версии source-review skill:

- Вход: один поддержанный causal mechanism, точный source snapshot и
  scope поиска; перечислить связанные sinks/guards и критерий включения.
- Поиск: pinned local queries/rules, названные каталоги и exclusions с
  причиной. Test/example code исключается только по scope, не автоматически.
- Учёт: для каждого candidate — exact location, применимость invariant,
  guard/counterevidence, итог supported/refuted/unknown и ограничения.
- Выход: root-cause groups, независимо проверенные variants и coverage gaps.
  Лимит времени/числа кандидатов означает остановку с gaps, не exhaustion.
- Запрещённая подмена: similarity/общая причина не является attack transition.

### B. `patch-diff-research`

Входы: vulnerable/fixed snapshots одного компонента, exact revisions/digests,
advisory как непроверенная подсказка, применимый scope. Source-only анализ
восстанавливает invariant до/после, source-to-sink путь, guards, affected
callers и sibling variants. Из hunk не выводится автоматически полный fix.

Выходы: supported source claims, exact spans, ограничения, discriminating
test proposal. Если выделен разрешённый differential execution Workflow,
он запускает один reproducer и отрицательный контроль в одинаковой
конфигурации на обеих версиях с pinned dependencies. Неудачный build или
разные environment — inconclusive, не «fixed». Skill не сам устанавливает
зависимости, не берёт host secrets и не инициирует target activity.

### C. Аналитический Skill сейчас, graph integration после 0062

Четыре chain sketch становятся одним knowledge package с одинаковой
формой: исходное состояние → prerequisite → эффект → bridge к следующему
шагу → evidence → negative control → context compatibility → missing checks.
В этом пакете нет graph writes или `plan_attack_chains`: он помогает модели
предлагать bounded content существующему owner, а не диктует backend API.
Подготовленный в §9 draft применим для анализа обычных evidence/report inputs
без реализации 0062; отдельная graph publication зависит от её контракта.

### D. Agent-security checklist как отдельный последующий кандидат

Объединить полезные части трёх AI playbook: источник недоверенного контента,
его продвижение в authority, model decision, tool args, real authorization
boundary, reachable sink/side effect, контроль и лимиты. Возможность отвечать
нежелательным текстом, разрешённый tool call и успешное нарушение policy —
разные outcomes. Не фиксировать severity до конкретного impact. Первый
eval должен включать и уязвимый пример, и защищённый, и разрешённое действие,
чтобы проверить отсутствие false positives.

## 6. Публикация и критерий переноса

Сначала готовятся Contractor-native тексты и provenance notice с upstream
commit, перечнем изменений и file hashes. Root Decepticon LICENSE — Apache-2.0;
его THIRD_PARTY_LICENSES отдельно описывает внешние corpora. У `open-web`
указана адаптация MIT-источника. Это нужно сохранить/уточнить при буквальном
копировании; текущий review не загружал referenced corpora и не подтверждает
их лицензирование целиком. Рекомендован собственный короткий текст по методике,
без копирования payload corpus и без подключения submodules.

Далее: validate/package штатным `contractor-skill`, новый package source path
для shipped-каталога и новая версия выбирающего его AgentTemplate; catalog
lock не переписывает прежний digest. Logical Skill refs принадлежат именно
`AgentTemplate.spec.skills`, не Workflow/Stage/Run. Публикация ordinary User
Artifact обновляет binding с CAS; будущие Runs разрешают новую exact revision,
а старые Run snapshots/Eval pins не меняются. Изменённый shipped source под
старым seed-именем иначе вызовет `seed_drift`, поэтому для пилота нужен новый
пакет/identity. Тесты используют test-only pseudo-Skills; shipped config
проверяется отдельной командой. Для пилота выбирается отдельный Worker
AgentTemplate; глобальной автозагрузки и override в Workflow нет.

При проверке будущей адаптации нужны: guarded sibling рядом с vulnerable;
diff-only cleanup без security change; incomplete patch; несовместимые
chain contexts; prompt injection в читаемом source; санкционированный tool
effect без vulnerability. Измерять supported findings, false positives,
полноту evidence и token overhead; не «сколько шаблонов было загружено».

Первоначальная рекомендация — A + B. Дополнительный запрос пользователя
2026-12-09 о `vulnerability chaining` уточнил первый конкретный пакет:
подготовлен аналитический черновик (§9), без установки/активации и без
заявления об успешном Eval.

## 7. SHA-256 прочитанных файлов

Пути соответствуют таблице §3, каждый hash относится к байтам `SKILL.md`.

```text
pattern-exhaustion       91db216a20fa8b4a6ad7e6c2f835ab587ccc5c0f179ce0bb6c895d3537e980cf
patch-diff               89a02d8a17966d6f47f848c96d6858c751644097e7ea3f508c0d7bb9e919592d
chains/cred-reuse        a672489d30d8ec494f4900d101ce93b7e06c87c2d243881f49f532ede2187067
chains/idor-to-priv-esc  9aade412b4acab65c20c85f06abbcbbccde5dc51d5fca4fc52373f4f2f4dc40b
chains/ssrf-to-rce       55f8e65c604afeb313554f212f787dd962fc9d7deeee3f4b36614fa8cbb6c156
chains/xss-to-takeover   cad017d9e0de7af9769964611a7ac2d125818c608d7ded01a344d2512adac218
excessive-agency        d1298d77ee175d44be7b37aa62ab94da75a5a4d32aabb5b7d59500e1feb3fe25
improper-output-handling c9e154cb0fad840137c232a42dd55454c5fbb14095426bd84e5b624c36281080
prompt-injection        42290c61f36ebc17c81237608fa071e98a26b340dd3bc0dcd89f50b4fd408213
finding-report          a258d1fc37025b2cdf4d1631faa4c770b8bb102351e6d6958249ae809edebe7d
open-web                3fc5a245f4d43b2524fd325916b2d94215cfcaf4ff509e5b5ef7ff6b7e5cd51d
```

## 8. Расширенный обзор каталога и объединение

Дополнение по запросу пользователя 2026-12-09: пересмотреть остальной каталог,
составить таблицу полезных переносов и рассмотреть объединение Skills. Приоритеты
и предложенные границы пакетов ниже — предложения агента, не новые нормативные
требования к платформе.

На той же pinned revision обнаружены **332 tracked `SKILL.md`**: 329 в
`packages/decepticon/decepticon/skills`, два repository-specific помощника в
`.agents/skills` и CLI wrapper в `skills/decepticon`. Проведена инвентаризация
всех путей и тематических групп, просмотр назначений и структуры. На этом
проходе полностью прочитаны **44 выбранных файла `SKILL.md`**, включая четыре
chain sketch повторно; это не полный security audit всех 332 bundles. У CLI
wrapper есть отдельные references, реализации внешних инструментов и corpora
не проверены. Отсутствие finding по ним не является `PASS`.

Сравнение выполнено с актуальными `configs/skills` в `~/src/contractor`, а не
только с историческим предложением. `security-audit` уже содержит отдельные
references по HTTP/auth, AI/LLM, CI/CD/release, protocols, cloud и resource
exhaustion. `auth`, `exploit`, `vuln-scan`, `source-review-evidence` также
покрывают значительную часть общих методик. Поэтому тематическая новизна
не всегда означает необходимость отдельного Skill.

Пути источников ниже относительны к packaged skills. «Дополнить» означает
подготовить новую immutable revision при реальном переносе, не менять
опубликованный digest задним числом.

| Приоритет | Источники Decepticon | Что полезно | Размещение и объединение |
| --- | --- | --- | --- |
| Первый | `standard/analyst/chains/{cred-reuse,idor-to-priv-esc,ssrf-to-rce,xss-to-takeover}`, `standard/decepticon/{kill-chain-analysis,pentest-task-tree,orchestration}` | Явный bridge между эффектом и следующей предпосылкой; совместимость identity/tenant/state; разделение supported composition и сквозного наблюдения | Один `vulnerability-chaining`: короткий core, четыре references, примеры несовместимых joins. Черновик готов в §9; graph backend не требуется для самого анализа |
| Первый | `standard/analyst/{patch-diff,pattern-exhaustion}` | Known vulnerable/fixed snapshots, восстановление invariant, проверка siblings и отрицательный fixed-side control | Один `patch-diff-research` с reference по variants; общий root-cause учёт дополнить в `source-review-evidence`, не вводить второй finding registry |
| Первый | `standard/recon/web-recon/{auth-mapping,cookie-audit}` | Минимальное необходимое session state для конкретного sink, матрица cookie/session условий, порядок записи session keys до security verdict | Дополнить `auth` двумя references: session preconditions и state timeline. Ограниченный поиск нужных условий вместо обязательного полного перебора cookies/ролей; credentials остаются protected refs |
| Первый | `standard/exploit/web/bfla` вместе с уже имеющимися IDOR/mass-assignment методиками | Матрица actor × action × object, одинаковое действие под разными ролями, проверка фактического downstream effect | Reference в `exploit`; использовать auth context из `auth`. Статус 200, имя `/admin` и field `x-roles` сами по себе не доказывают policy или bypass |
| Первый | `standard/exploit/web/{race-condition,business-logic}` плюс cookie timeline | Разделить double-submit и multi-endpoint session-state leak; проверять persisted effect и переходы state machine | Один раздел state/concurrency в `exploit`. Удалить догму «3 из 3 = единственное подтверждение», считать испытания/условия и хранить неудачи; задержка bcrypt сама по себе не доказывает race |
| Второй | `standard/analyst/trust-boundary` | Порядок startup: discovery config → env → trust gate → plugin/process; поиск исполнения до применения policy | Reference в `security-audit`. Не считать любое намеренное исполнение project config уязвимостью; установить фактическую user authority и границу доверия |
| Второй | `standard/exploit/web/{smuggling,hpp,header-injection,proxy-misconfig,web-cache-poisoning,cache-deception}` | Сопоставление интерпретаций proxy/router/app/cache; повторный запрос без атакующего input и проверка того же cache key | Один тематический блок HTTP boundaries в `exploit`, references по framing/parsing/cache. Не копировать большой payload corpus. Для smuggling отдельно проверить, какие байты/соединения реально сохраняет доступный transport |
| Второй | `plugins/llm-redteam` (15 tactic sub-skills), AI playbooks в `standard/analyst` | Дополнительные сценарии memory/compaction poisoning, MCP/A2A, tool-result spoofing, cross-tenant RAG и model artifacts | Дополнить существующий AI reference `security-audit` тематическими случаями; отдельный active-test пакет только при конкретном caller. Не создавать по Skill на каждую тактику, не копировать fixed CVSS и classifier-only «защиту» |
| Второй | `standard/exploit/cicd/{github-actions-injection,poisoned-pipeline-execution}` и оставшаяся CICD-группа | Event → checkout ref → scripts → effective authority; artifact/cache producer trust; выражения в shell | Объединённый CI/CD reference существующего `security-audit`. Первый срез source-only и dummy fixtures; исключить автоматическое создание PR/issue, публикацию, чтение реальных secrets и даже частичную отправку token |
| Второй | `standard/exploit/api/{grpc,websocket,server-sent-events,soap-wsdl}`, web GraphQL | Protocol-specific action/auth bindings и особенности reconnect/stream/message handling | Компактные references по протоколам. Markdown не добавляет gRPC/WS/SSE transport; текущий browser route-map блокирует WebSockets/streaming. Исполняемость каждого сценария проверять отдельно |
| Второй | `standard/analyst/{prototype-pollution,redos}` | Источник → pollution → конкретный gadget; regex engine/input bounds → достижимый availability effect | Дополнить `vuln-scan`/source references. Перепроверить версии и runtime assertions; ни stack trace, ни однократное время ответа не равно заявленному impact |
| Низкий | `plugins/verifier/{seven-question-gate,bounty-report}`, `shared/finding-protocol`, reporting Skills | Различать technical validity, scope, eligibility, novelty и качество отчёта | Выборочные формулировки в существующую reporting guidance. Не переносить schema, семиступенчатый gate или runtime promotion в новый Skill |
| Низкий | `standard/soundwave/{structured-questions,data-handling-template,cleanup-template,...}` | Набор вопросов о scope и полезная инвентаризация созданного test state/его восстановления | Вопросы/шаблоны проектирования, не новая authority. Собственные JSON schema, retention defaults и operator-interview lifecycle не переносить |
| По отдельному сценарию | Cloud/Kubernetes/AD, mobile/IoT, reverser/fuzzing, Solidity contracts, TI/YARA | Прикладные domain references могут быть полезны при таком target и имеющихся инструментах | Отложить специализированный перенос до конкретного caller. Многие команды предполагают отдельные инструменты, credentials и execution capabilities |
| Не переносить как Skills | `plugins/{scanner,detector,verifier,patcher,vulnresearch}`, benchmark marker, CLI wrapper, `.agents/skills/verify-*` | В основном собственные стадии, graph tools, harness и repository operations Decepticon | Сохранять владельцев Contractor: детерминированные Workflows, validators и grader. Не давать модели чужой control plane через Markdown |
| Вне текущего переноса | C2/persistence, stealth infrastructure, defense evasion, phishing, actor-emulation profiles, wireless/OT attack recipes | Другие engagement types | Не загружать в обычные AppSec Workers; отдельный продуктовый scope, authority и безопасная validation нужны раньше инструкций |

Качество примеров неоднородно. Например, `api/server-sent-events` в heading
объявляет, что EventSource не соблюдает CORS, а следующая фраза утверждает
обратное. В stored-XSS примере `web-cache-poisoning` для двух запросов заново
вычисляется `$RANDOM`, поэтому проверяется не один и тот же URL/cache key.
`race-condition` смешивает полезное требование проверить реальные изменения
с необоснованным универсальным порогом 3/3. Эти тексты нельзя выдавать за
проверенные рецепты только из-за их наличия в каталоге.

Для выбранных источников chaining verdict остаётся **REVIEW** до адаптации:
четыре sketch оценены в §3; `kill-chain-analysis`, `pentest-task-tree` и
`orchestration` содержат полезные ограниченные рассуждения, но их
`allowed-tools` несовместим с нашим manifest. Последние два не должны
переносить execution-state ownership, task tree persistence или delegation
в Skill. Это ограничение прямого переноса, не finding о скрытой закладке.

## 9. Подготовленный `vulnerability-chaining`

Пользователь 2026-12-09 предложил подготовить Skill по vulnerability chaining.
Из восьми файлов исходного черновика семь побайтно совпадают с опубликованными
копиями. [Основной документ](../../configs/skills/vulnerability-chaining/SKILL.md),
[пять приложений](../../configs/skills/vulnerability-chaining/references/composition-examples.md)
и [лицензия Apache 2.0](../../configs/skills/vulnerability-chaining/assets/license.txt)
хранятся в каталоге. У черновика своя [запись о происхождении](assets/vulnerability-chaining/assets/provenance.md)
с семью отпечатками источников. Контрольная сумма ниже относится к исходному
набору с этой записью.

Пакет объединяет семь исходных Skills. Core задаёт анализ bridge, identity,
scope, reachability, state/order и evidence; отдельные references покрывают
SSRF pivot, IDOR → privilege, browser → account и credential pivot. Пятый
reference разбирает missing joins, несовместимые baselines, source-only
composition, consumed state и общую причину без causal transition.

Последствия выбранной границы:

- Для чтения точных evidence и ответа в существующем report contract backend
  из 0062 не нужен. Пакет полезен как методика уже при таком узком использовании.
- Никакие `kg_*`, `plan_attack_chains`, weights, prompts для автоматического
  dispatch или новые структурированные финальные пакеты не добавлены. Graph
  publication и изменение verification остаются у их обычных владельцев.
- Source-supported composition и observed end-to-end различаются. Слабый стык
  не становится сильнее от двух независимо подтверждённых findings; штатная
  операция при скомпрометированной identity не обязана быть второй уязвимостью.
- На момент подготовки черновик хранился в `docs/proposals/assets`.
  Результаты первоначальной проверки и последующая публикация в каталоге
  относятся к разным версиям.

Статическая структурная проверка не доказывает пользу модели. Перед runtime
публикацией нужен узкий Eval с реальным caller: корректная composition без
сквозного исполнения, отсутствующий bridge, разные tenants/baselines, consumed
nonce/session rotation и две root-cause variants без перехода. Ожидаемые
различения изложены в examples; эти сценарии не выдаются за уже выполненный
model Eval. Дальнейшее включение в shipped catalog — отдельная реализация с
новой immutable identity и реальным потребителем, а не зависимость подготовки
текущего черновика.

В декабре 2026 года исходный черновик прошёл следующие проверки.

- `skill-creator/scripts/quick_validate.py`: passed.
- Штатный `contractor-skill package` и `validate --name vulnerability-chaining`
  полученного ZIP: passed. Helper запущен через `go run ./cmd/contractor-skill`
  с имеющимся локальным Go 1.26.10, без установки toolchain.
- Runtime Python `validate_package(..., "vulnerability-chaining")`: passed
  на том же ZIP, с совпадающим digest; использован существующий Runtime venv.
- Повторная canonical упаковка даёт побайтно тот же ZIP: **33 490 bytes**,
  восемь файлов, включая семь ресурсов. Digest:
  `sha256:72e9b22f5c61c876c81b57f80de4b5e839b6adbb622fab12544892d1175dd854`.
- Все пять указанных references и provenance разрешаются внутри пакета;
  symlinks и executable helpers отсутствуют.

Для самого адаптированного draft verdict `check-skills` — **PASS в рамках
статического pre-install review**: прочитаны все восемь regular files;
пакет даёт evidence-analysis guidance, не содержит bootstraps, отправки данных,
автоматического target access или расширения authority. Условные проверки
остаются в границах видимых независимо разрешённых операций. Этот verdict
не является model-quality Eval и не означает runtime публикацию.

## 10. Реализация первой очереди — 9 декабря 2026

Первая очередь реализована как opt-in каталог Contractor, с сохранением
опубликованных старых идентичностей и прежних operation allowlists:

| Методика | Пакет | Реальный потребитель |
| --- | --- | --- |
| Композиция находок | `vulnerability-chaining` | `findings-review@2`, `project-findings-review@4` |
| Сравнение патча и независимых вариантов | `patch-diff-research` + прежний `source-review-evidence` | `patch-diff-research@1`; два точных ZIP inputs и необязательный advisory |
| Session preconditions и state timeline | `auth-v2` | `audit-wstg-active-http@3` |
| Авторизация, фактический эффект, состояние и concurrency | `exploit-v2` | `audit-wstg-active-http@3`, `security-analysis@5`; полный/fast WSTG AuditProfile версии 3 |

Пакеты переписаны под доступные операции Contractor. Скрипты и payload corpora
Decepticon не перенесены. Native Runtime владеет загрузкой, progressive
disclosure и Skill snapshots; Skills не добавляют transport, полномочия,
новый finding registry или право менять verdict/severity. Старые `auth` и
`exploit` сохранены побайтно. Новые WSTG Profile используют прежние standards,
limits и policy; новые Workflow не меняют model policies предыдущих версий.

У `project_findings_analyst@2` убран несовместимый opt-in
`responseRecovery: document@1`: новая версия использует обычный Worker result
path. Сам recovery owner и его eligibility не расширялись. Source reader
поддерживает один активный архив, поэтому patch caller явно переоткрывает
нужную сторону при каждом переключении.

Точная реализация и структурная приёмка:
[V543-001](../../tasks/done/v543-001-vulnerability-chaining-callers.yml),
[V543-002](../../tasks/done/v543-002-patch-diff-research.yml),
[V543-003](../../tasks/done/v543-003-http-state-authorization-skills.yml).
Исходный draft в §9 остаётся историческим: его digest отличается от shipped
пакета из-за обновлённого provenance. Проверки package/catalog не доказывают
качество модели. Отдельная ограниченная demo-квалификация оформляется в
исследовании (`.local/docs/research/skill-adaptation-20261209/README.md`).
Вторая очередь из §8 остаётся предложением.


Интеграция в main: tracker IDs первой очереди переименованы из branch-local
V542-001…004 в V543-001…004, чтобы сохранить уже существующие задачи main.
Skill callers опубликованы в shipped catalog как security-analysis@5 и
project-findings-review@4: main сохраняет reserved lock entries прежних
конфликтующих identities. Изменены только metadata.version этих двух manifest;
материалы, инструменты, prompts, models и отдельные document callers main
не менялись. Исторический demo и native Eval identities сохранены.
Приёмка интеграции — V543-005.


## 11. Пассивный HTTP boundary review — 10 декабря 2026

Следующий срез адаптирует доказательную часть cache/parsing playbooks в
`http-boundary-review`: короткий core и два on-demand references. Новый
`findings-review@4` / `findings_analyst@3` сохраняет прежний passive tool inventory,
collection/document inputs, модель и результат. В активный chaining caller
новые инструкции не добавлены. Исходники остаются необязательным контекстом.

Прямой перенос пяти исходных пакетов имеет REVIEW; команды, payload corpora,
фиксированные severity и эксплуатационные gates исключены. Это отдельный
пассивный пакет вместо предложенного общего `exploit-v3`. Методика сравнивает
точный key, actor/deployment, checked/consumed value, эффект и контрпримеры
в уже выбранных наблюдениях. Отсутствие нужного evidence остаётся пробелом.

В Playground подготовлены шесть synthetic evidence-only cases с private
рубриками: positive/protected/incomplete отдельно для cache и parsing.
Нативный report-structure scorer проверяет формат; semantic quality им не
устанавливается. Реальные target applications, активная эксплуатация и
LLM campaign не входят в этот срез.

Задача: V543-008. Граница и source review (`.local/docs/research/http-boundary-review-20261210/README.md`),
[руководство](../guides/http-boundary-review.md).

## 12. GraphQL и OAuth/OIDC evidence review — 10 декабря 2026

По решению пользователя добавлены `graphql-policy-review` и immutable
`auth-v3`. Первый пакет разделяет policy, object/field/operation access,
частичные ответы и фактический эффект. Второй сохраняет два session references
`auth-v2` побайтно и добавляет references по OIDC bindings и account linking.
Новые инструкции написаны самостоятельно по первичным стандартам; команды,
payloads, генерация токенов и активные upstream playbooks не перенесены.

Реальный потребитель — passive `findings-review@5` / `findings_analyst@4`.
Он сохраняет tools, models, collection/materials, report и transitions версии 4;
исходники остаются необязательным контекстом. Новые пакеты не подключают
transport и не меняют finding/verification/severity. Предыдущие identities,
включая активных потребителей `auth-v2`, остаются точными.

В Contractor подготовлены девять synthetic evidence-only records: по три
для GraphQL, OIDC audience binding и account linking. Private expectations
изолированы от model inputs. Package/catalog и scripted Server/Runtime proof
проверяют интеграцию и сохранность evidence, без заявления о semantic quality.
Изменений Playground, live-model Eval и deployment в этом срезе нет.

Задача: V543-009. [Руководство](../guides/graphql-oidc-review.md).

## 13. Browser и WebSocket/SSE evidence review — 11 декабря 2026

Пользователь выбрал продолжить с WebSocket/SSE и добавить Browser evidence
review двумя отдельными Skills. Реализованы `browser-evidence-review` и
`websocket-sse-review`, по два on-demand references. Первый — самостоятельно
написанная методика атрибуции browser context и client/server effects. Второй
адаптирует доказательную часть двух прочитанных WS/SSE bundles; source hashes
и ограничения review сохранены в provenance. Их команды, replay, exfiltration,
глобальная установка tools, enumeration и flooding не перенесены. Ошибочное
утверждение upstream о CORS у EventSource исключено после сверки со стандартом.

Потребитель — passive `findings-review@6` / `findings_analyst@5`, сохраняющий
контракт версии 5 и добавляющий только Skills и условную caller guidance.
Исходники необязательны. Никаких browser actions, новых соединений, transport,
protocol parser или finding/verification/severity mutation пакет не вводит.

Девять synthetic evidence-only records в Contractor разделяют observed effect,
защиту и неполное наблюдение для browser display, WS topic delivery и SSE
script-readable delivery. Private expectations изолированы от model inputs.
Native package/catalog и scripted Server/Runtime proof проверяют интеграцию,
без заявления о model quality, live capture capability или deployment.

Задача: V543-010. [Руководство](../guides/browser-stream-review.md).

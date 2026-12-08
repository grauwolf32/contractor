# Skills Decepticon: выборочная проверка и план адаптации

Статус: **оценка и предложение**, 2026-12-09. Пользователь спросил о полезных
Skills и возможном переносе. Ни установка, ни активация, ни изменение shipped
конфигураций не выполнялись. Два функциональных предложения:
[command output](0061-command-output-artifacts.md) и
[attack paths](0062-evidence-backed-attack-paths.md).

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
`a3fa57b60a23b47c17afd15adfd63a49b78bb032`. В каталоге обнаружены 329
`SKILL.md`; **полностью прочитаны выбранные 11**, перечисленные ниже.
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

### C. Attack-path references после 0062

Четыре chain sketch становятся одним компактным ресурсом с одинаковой
формой: исходное состояние → prerequisite → эффект → bridge к следующему
шагу → evidence → negative control → context compatibility → missing checks.
В этом пакете нет graph writes или `plan_attack_chains`: он помогает модели
предлагать bounded content существующему owner, а не диктует backend API.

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

Сейчас готова оценка; нет установленных/активированных адаптаций и нет
заявления об успешном Eval. Для первого переноса рекомендованы A + B.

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

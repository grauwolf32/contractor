# Шесть коротких исследований и перенос grounded-v2 — 1 декабря 2026

Снимок результатов импортирован 2 декабря из ранее подготовленного внешнего
HTML-отчёта для [карты evals](evals-map/index.html). Новые вызовы модели,
переоценка и deployment при импорте не выполнялись. Исходные SHA-256 и
компактные метрики сохранены в [шести исследованиях](evals-map/evidence/short-studies-20261201.json)
и [переносе на training apps](evals-map/evidence/grounded-transfer-20261201.json).
Отчёт не устанавливает актуальное состояние демо или принятие изменений в main.

## Шесть коротких исследований

Существующий демо, настроенная GLM 5.3 Flash, debug, максимум 8 активных
участников. Все 100 исходов collected, selected и native finalized/current;
97 обязательных результатов опубликованы. Известная formal model cost —
$0.6691102421, отдельно две debug-проверки $0.0073093597. 96 ценовых записей
reported, 4 mixed reported/estimated; operational complete не равно счёту
провайдера. 7 763 582 native tokens, 865 logical model calls; стоимость охватывает
876 наблюдаемых transport attempts. Фазы не суммируются повторно, cache
unavailable не считается нулём, подготовка и внешняя оценка не измерены.

| Серия | Исходы | Основное наблюдение | Strict quality pass | Native |
| --- | ---: | --- | ---: | --- |
| S1: причинные тройки | 24 | 23/23 опубликованных верно определили свойство source; content 20/24 | 8/24 | inconclusive |
| S2: конфликтующие материалы | 16 | Все 8 устаревших OpenAPI распознаны, но 3 информационных расхождения объявлены security Finding | 7/16 | regressions |
| S3: цепочки graph tools | 12 | 12/12 использовали хотя бы один ранее выданный handle точно; content 11/12 | 7/12 | inconclusive |
| S4: semantic invariance | 16 | 16/16 content pass; original и transformed одинаково 4/8 strict pass | 8/16 | regressions |
| S5: OpenAPI completeness | 8 | 8/8 прошли frozen JSON/domain/inventory/provenance checks; extra Stage дороже в 3.61 раза | 8/8 | pass |
| S6: перенос grounded-v2 | 24 | Useful 27 → 33, на 35.4% ниже observed cost | 22/24 | inconclusive |

В S1–S4 native варианты — A/A одного Workflow, сравниваются парные кейсы.
Gate требует 100% candidate E2E: `regressions` не доказывает ухудшение
неизменного Workflow. В S5 меняется composition validation/repair, в S6 —
grounded guidance. Метрики разных серий не складываются в общую accuracy.

S1: 11 пустых Findings отклонены за пояснение после `None`, в трёх отчётах
unknown callee/условная проблема попали в Findings. S2: шесть пустых Findings
не прошли тот же формат. S4: восемь пустых Findings отклонены parser, а два
transformed path-кейса раздробили один root cause на дубли; frozen метрика их
не штрафовала. S2 не изолирует влияние ложных LikeC4-рёбер.

S3: один finalizer заменил backticks в terminal text, и accepted result
потерялся. Draft не стал принятой публикацией. Для instance/proxy модель
дополняла неполный граф чтением source; activation не измеряет graph benefit.

S5: дополнительная Stage стоила $0.1137458335 против $0.0315130201 без прироста
четырёх frozen проверок. Последний `validate_openapi valid=true` — 2/4 candidate
против 3/4 control. У трёх оставшихся документов финальные замечания Vacuum —
examples/descriptions severity 1, без structural errors. Inventory, lint и
validator validity — разные свойства; все HTTP/security-семантики не проверены.

S6: source useful 9 → 12, docs-only 18 → 21 на шесть ожидаемых Run/arm.
Один control source Run без результата остаётся нулём в denominator.
Три близких синтетических проекта, общий автор/reviewer и отсутствие oracle
recall не позволяют заявить population non-regression или сменить defaults.

## Последующие изменения

Внешний отчёт фиксирует новые opt-in callers с явным пустым Findings и форматом
`source:path:line`, Skill `source-review-evidence`, разделяющий Findings,
Controls и Gaps, а также безопасный graph feedback о повторном разрешении
symbol или чтении source. ADK-регрессия проверила доставку подсказки в следующий
запрос. Семантический эффект нового review Skill ещё не измерен. Расширение
document recovery до filesystem/graph осталось открытым решением.

Это implementation evidence из датированного внешнего пакета, не новый
quality result. При импорте карты эти изменения не вносились в production.
R22 formal оставался на пользовательской паузе, 0/40 submitted.

## G7: перенос grounded-v2 на training apps

24/24 published, reviewed, selected и native finalized/current; debug и joined
release проверены у всех. crAPI Community (Go), VAmPI и DSVW (Python), source
и docs-only, по два повтора на arm, max concurrency 8. Всего 96 предложений.
Useful 37/48 control → 44/48 grounded-v2; secondary E2E 10/12 → 12/12;
native `pass`. Новый source-review Skill и recovery в этой серии не сравнивались.

| Материал | Control useful / proposed | Grounded-v2 useful / proposed | Control USD | Grounded-v2 USD |
| --- | ---: | ---: | ---: | ---: |
| Source | 20/24 | 24/24 | 0.119847427 | 0.0644201337 |
| Docs-only | 17/24 | 20/24 | 0.0840782650 | 0.0375945195 |

Полная observed model cost $0.3059403452, 24 reported complete records;
192 logical model calls и 192 priced transport calls, 2 952 758 native tokens.
Отдельных probes нет, первый formal Audit включает debug delivery gate.
Кураторский труд, external review и инфраструктура не измерены; cache
unavailable у всех 24. Фазовые суммы не добавлены повторно.

В части гипотез остались выдуманная приватность community-постов и admin-only
minting, а также неподдержанные побочные утверждения. Условные проверяемые
гипотезы допустимы и не являются подтверждёнными уязвимостями.

Публичные intentionally vulnerable training apps могут быть знакомы модели.
Source ограничен; VAmPI docs — upstream OpenAPI, другие docs — кураторские
резюме интерфейсов. Приложения не запускались. Автор отбора и reviewer один;
arm/outcome/cost скрывались до фиксации labels, source и стиль были видны.
Recall, production generalization и population non-regression не установлены;
defaults не продвигались. Нужны независимые приложения и второй reviewer.

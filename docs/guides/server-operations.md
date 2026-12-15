# Серверные операции в Workflow

В Node Studio откройте **Blocks → + Server operation**. Выберите группу
или введите точную ссылку, например `artifact-text-diff@1`. Перед добавлением
Studio покажет обязательные и необязательные входы, аргументы, выходы и
условия записи. В уже настроенном этапе **Change operation** меняет только
ссылку. Проверьте оставшиеся привязки и переходы, затем запустите проверку
черновика на Server.

**Версии Workflow и операций независимы.** Например, Workflow
[`document-merge@3`](../../configs/workflows/document_merge_v3.yaml)
сначала вызывает `document-merge@2`. После успешного слияния он вызывает
`artifact-text-diff@1`, чтобы показать правки относительно текущей версии.
Ни один из этих шагов не заменяет документ проекта. Прямую запись выполняет
`document-apply@1`. Публикация выходных материалов Workflow настраивается
отдельно.

## Перед обновлением существующей установки

Удалены операции `audit-report-diff@1` и `document-merge@1`, одноимённые
Workflow и Workflow `audit-report-diff@2`. Экспорт отчётов сохранён.
Для слияния с отчётом выберите Workflow `document-merge@2` или `@3`.
Версия `@3` также публикует документ и патч в проекте. Перед обновлением
проверьте установленные Workflow, закреплённые версии Audit и Eval, снимки
Run и Stage. Если они ссылаются на удалённые операции, остановите обновление.
[CAT-R78](../spec/configuration/catalog.md#cat-r78) требует строгой проверки
снимков. Сохранённая контрольная сумма не заменяет обработчик.

Для проверки манифеста используйте `manifest-check@1`. На него перешли
`artifact-archive@4`, `analysis-provenance-check@2`, `openapi-from-analysis@5`
и `likec4-from-analysis@5`. Обе прежние операции сняты с поставки.

Сборки Markdown используют `document-compose@3`. Для передачи отдельных
файлов укажите именованные входы. Для выборки задайте один вход `materials`.

Прежние ссылки на операции с префиксом `research-` сняты с регистрации.
В Workflow `research-predict@3` операция `evaluate-rules@1` требует словарь.
Чтобы получить бинарный результат, выберите вторую группу входов без
`vocabulary`. Если словарь объявлен, его отсутствие приводит к ошибке.
Для собственных Workflow замените ссылки на операции в новой версии
манифеста. В таблице слева указаны прежние имена без префикса `research-`.

| Прежнее имя | Операция для новой версии Workflow |
| --- | --- |
| `input` | `parameter-to-artifact@1` |
| `registry` | `registry-snapshot@1` |
| `predict` и `forecast` | `evaluate-rules@1` со словарём и без него соответственно |
| `compare` | `compare-predictions@1` |
| `select` и `observe` | `select-check@1` и `record-observation@1` |
| `prepare` и `frontier` | `resolve-observations@1` и `rank-candidates@1` |
| `next` и `update` | `select-action@1` и `apply-action-result@1` |

Для сверки карты выберите Workflow `sitemap-openapi-reconcile@3`.
Запись в проект выполняет только `sitemap-openapi-apply@2`. Передайте ему
те же исходные материалы. Если изменилась выбранная версия источника или
пользователь отредактировал карту, заново проверьте результат сверки.

## Сколько раз операция объявлена в поставке

Срез от 15 декабря 2026 года, граф `7623ff0a8f53`. В столбце
«Все» учтены все 127 версий Workflow, в «Последние» — максимальная
числовая версия каждого из 77 имён. Единица подсчёта — один этап с явным
`operation.ref`. В последнем столбце приведён один пример такого этапа.
У строк с нулём там указаны проверки или примеры вне поставляемого каталога.

| Операция | Назначение | Все | Последние | Пример или проверка |
| --- | --- | ---: | ---: | --- |
| `artifact-text-diff@1` | Сравнивает два текста UTF-8 и выдаёт патч. Без `before` объясняет, почему сравнение пропущено. | 16 | 7 | [`artifact-text-diff@2` · transform](../../configs/workflows/artifact_text_diff_v2.yaml) |
| `source-diff@1` | Сравнивает ZIP с исходниками по путям и хешам. Для изменённых текстов строит патч. | 2 | 1 | [`source-diff@2` · transform](../../configs/workflows/source_diff_v2.yaml) |
| `openapi-diff@1` | Сравнивает контракты по HTTP-методу и пути. Без `before` возвращает пустые списки изменений и пояснение. | 9 | 4 | [`openapi-diff@2` · transform](../../configs/workflows/openapi_diff_v2.yaml) |
| `document-merge@2` | Объединяет построчные правки к общей основе. При конфликте сохраняет только отчёт в Run. | 3 | 1 | [`document-merge@3` · merge](../../configs/workflows/document_merge_v3.yaml) |
| `json-merge@1` | Объединяет независимые изменения полей JSON, даже если они на одной строке. Массив сравнивает целиком. | 1 | 1 | [`document-merge-json@1` · merge](../../configs/workflows/document_merge_json.yaml) |
| `document-rebase@1` | Переносит правки из результата Run на выбранную версию документа проекта. Сохраняет отчёт о конфликте. | 3 | 1 | [`document-rebase@2` · rebase](../../configs/workflows/document_rebase_v2.yaml) |
| `document-apply@1` | **Запись в Project.** Принимает проверенный результат, если текущая версия совпадает с выбранной. При конфликте нет замены и отчёта. | 1 | 1 | [`document-apply@1` · apply](../../configs/workflows/document_apply.yaml) |
| `document-validate@1` | Проверяет синтаксис одного JSON или YAML. Отчёт указывает точную версию файла. | 2 | 2 | [`document-merge@4` · validate](../../configs/workflows/document_merge_v4.yaml) |
| `document-compose@3` | Собирает именованные разделы Markdown в порядке имён или выбирает Markdown из одной проверенной выборки. Включает оглавление и ссылки на ревизии. | 2 | 2 | [`document-compose-materials@2` · transform](../../configs/workflows/document_compose_materials_v2.yaml) |
| `artifact-copy@1` | Создаёт в Run копию точной версии файла с сохранением типа и содержимого. | 6 | 5 | [`artifact-copy@2` · copy](../../configs/workflows/artifact_copy_v2.yaml) |
| `memory-snapshot@1` | Экспортирует выбранные заметки Memory в обычный JSON-файл текущего Run. | 0 | 0 | [пример Memory](../../api/testdata/server-operation-memory-snapshot.json) |
| `artifact-manifest@1` | Перечисляет точные версии, размеры, типы и хеши выбранных файлов. | 13 | 5 | [`artifact-manifest@1` · transform](../../configs/workflows/artifact_manifest.yaml) |
| `manifest-check@1` | Режим `exact` сверяет весь набор. Режим `subset` допускает дополнительные записи. Только при необязательном манифесте его отсутствие даёт `unverified`. | 4 | 4 | [`artifact-archive@4` · verify](../../configs/workflows/artifact_archive_v4.yaml) |
| `artifact-archive@1` | Упаковывает именованные файлы и манифест в ZIP. | 3 | 1 | [`artifact-archive@2` · transform](../../configs/workflows/artifact_archive_v2.yaml) |
| `material-set-merge@1` | Объединяет две выборки материалов без дубликатов, сохраняя исходные ссылки. | 1 | 1 | [`material-set-merge@1` · transform](../../configs/workflows/material_set_merge.yaml) |
| `workspace-overlay-merge@1` | Сводит два состояния рабочего пространства с общей ZIP-основой. Отклоняет конфликтующие изменения. | 1 | 1 | [`workspace-overlay-merge@1` · transform](../../configs/workflows/workspace_overlay_merge.yaml) |
| `sitemap-reconcile@1` | Показывает изменения карты по OpenAPI без записи в общую карту. Копии карты и отчёта необязательны. | 1 | 1 | [`sitemap-openapi-reconcile@3` · reconcile](../../configs/workflows/sitemap_openapi_reconcile_v3.yaml) |
| `sitemap-apply@1` | **Запись в Project.** Обновляет общую карту при совпадении условий. Запись возможна и без выходных файлов. | 1 | 1 | [`sitemap-openapi-apply@2` · apply](../../configs/workflows/sitemap_openapi_apply_v2.yaml) |
| `openapi-prepare-work@1` | Формирует список работ по контракту. Использует строковые параметры и при выборе запросов принимает необязательный JSON `request_values`. | 4 | 2 | [`openapi-prepare-work@1` · prepare](../../configs/workflows/openapi_prepare_work.yaml) |
| `publish-findings@1` | **Запись в Project.** Принимает пару `candidates` и `evidence` либо набор `materials`. Выдаёт сводку без файлов. При остановке уже записанные элементы сохраняются. | 17 | 15 | [`audit-openapi-nuclei-scan@2` · publish](../../configs/workflows/audit_openapi_nuclei_scan_v2.yaml) |
| `registry-snapshot@1` | Фиксирует выбранные версии гипотез из проекта в реестре `registry`. | 1 | 1 | [`research-predict@3` · snapshot](../../configs/workflows/research_predict_v3.yaml) |
| `evaluate-rules@1` | Со словарём строит типизированную таблицу. Без привязки словаря выдаёт бинарный прогноз или открытый результат только внутри Run. | 1 | 1 | [`research-predict@3` · compute](../../configs/workflows/research_predict_v3.yaml) |
| `compare-predictions@1` | Сопоставляет таблицу с выбранными наблюдениями проекта, выдаёт `comparison` и рекомендует следующий шаг. | 1 | 1 | [`research-compare@3` · compare](../../configs/workflows/research_compare_v3.yaml) |
| `select-check@1` | Для фиксированного набора `proposals` и стратегии выдаёт решение `decision` о выборе измерения или остановке. | 0 | 0 | [проверка выбора](../../tools/researchcycle/assignment.py) |
| `record-observation@1` | Перепроверяет решение и добавляет измерение `measurement` в обновлённый набор `proposals`. | 0 | 0 | [пример повтора](../../tests/e2e/testdata/research-cycle/repeat-workflow.yaml) |
| `resolve-observations@1` | Для бинарного дерева проверяет источники выбранных наблюдений в проекте и разделяет их на `facts` и `evidence`. | 0 | 0 | [проверка отбора](../../internal/artifactops/research_prepare_test.go) |
| `rank-candidates@1` | По дереву, фактам и наблюдениям ранжирует варианты с учётом общего шума источника. Результат — `frontier`. | 0 | 0 | [проверка шума](../../internal/artifactops/research_frontier_test.go) |
| `parameter-to-artifact@1` | Сохраняет JSON из выбранного обязательного строкового параметра как `handoff/collected` только внутри Run. | 0 | 0 | [передача коллекции](../../tools/researchcycle/assignment.py) |
| `select-action@1` | Выбирает разрешённое действие или останавливает цикл. Проверяет достаточность доказательств, если автор явно включил правило. | 6 | 4 | [`research-cycle@2` · check и exhausted](../../configs/workflows/research_cycle_v2.yaml) |
| `apply-action-result@1` | Применяет результат выбранного действия или загружает наблюдения из сравнения проекта. Сохраняет точную ревизию состояния в Run. | 5 | 3 | [`research-cycle@2` · update](../../configs/workflows/research_cycle_v2.yaml) |

Из **30** операций в поставке используются **24**. На них ссылаются
**104 этапа** в 61 версии Workflow. В последних версиях используются
**24 операции** на 66 этапах в 38 Workflow.

### Как выбрать проверку

- Для сборки разделов из одной смешанной выборки выберите
  [`document-compose-materials@2`](project-workflows.md#assemble-markdown-from-a-mixed-selection).
  Передайте `materials`. Сервер проверит всю выборку и включит только
  `text/markdown`. Если нужны два или три раздела в заданном вручную порядке,
  используйте Workflow `document-compose@3` с именованными входами.

- [`artifact-archive@4`](../../configs/workflows/artifact_archive_v4.yaml)
  принимает `source`, `document` и независимый `manifest` ровно для этих двух
  файлов. При несовпадении ZIP не создаётся. Совпадение подтверждает состав и
  содержимое. Происхождение манифеста нужно проверять отдельно.
- Для JSON-объектов выбирайте [`document-merge-json@1`](../../configs/workflows/document_merge_json.yaml).
  В [сравнении на 12 примерах](../research/json-merge-20261215.md) он объединил
  все 12, построчная версия — 6. Выберите общую основу `base`, текущую версию
  `left` и предложенную `right`. Вложенные объекты сливаются по ключам.
  Удаление поля отличается от `null`, числа `1` и `1.0` различаются.
  Несовместимые правки одного поля или массива останавливают слияние.
  Проверьте `merge_patch` относительно `left`. Для принятия `merged_document`
  в `document-apply@1` укажите `base_input=left`. [Пример слияния](project-workflows.md#merge-json-objects).
- [`document-merge@4`](../../configs/workflows/document_merge_v4.yaml)
  и [`document-rebase@3`](../../configs/workflows/document_rebase_v3.yaml)
  проверяют результат построчных правок до создания патча. Этот путь подходит
  для YAML и JSON с массивом в корне. При ошибке синтаксиса промежуточный
  файл остаётся в Run. При успехе `validate/report` указывает проверенную
  версию, а итоговый документ сохраняет её байты. Для обычного текста доступны
  `document-merge@3` и `document-rebase@2`.
- **Performance → Server operations** показывает число завершившихся попыток
  и их суммарное время по точной версии операции с запуска Server. Повторы
  учитываются отдельно. При перезапуске счётчики обнуляются. Отключённый
  сбор не даёт оснований считать, что вызовов не было.

### Как сверить числа

1. Выполните `make operation-catalog-check ui-generate-check docs-dependencies-check`.
   [Список Studio](../../ui/src/api/generated/server-operations.json) содержит
   полный набор ссылок, включая те, которые отсутствуют в графе.
2. В [графе зависимостей](../spec/audit-workflow-dependencies.html) используйте
   рёбра из `Stage` в `ServerOperation` с `view=stages`. Каждое соответствует
   `spec.stages.<имя>.operation.ref` в исходном YAML. Представление `catalog`
   отражает те же связи на уровне Workflow. Складывать их нельзя.
3. Для второго среза выберите максимальную версию по **всем** Workflow каждого
   имени до подсчёта этапов. В этом срезе все версии — положительные целые.
   Если появятся другие форматы, сначала согласуйте порядок выбора. Закреплённые
   версии при таком подсчёте остаются без изменений.

В срезе нет этапов `call`. При их компиляции Server дополнительно создаёт
`artifact-copy@1` для результата выбранной ветви по
[WFL-R108](../spec/configuration/workflows.md#WFL-R108). Это отдельный
источник вызовов. Повторные исполнения, созданные инструментами Workflow,
тестовые примеры и каталоги конкретных установок в таблицу не входят.
По этим числам нельзя судить о частоте выполнения или стоимости.

## Как выбирать операции для работы с наблюдениями

**Общий путь для новых задач** — `registry-snapshot → evaluate-rules → compare-predictions`.
В [research-predict@3](../../configs/workflows/research_predict_v3.yaml)
первый шаг фиксирует отбор из проекта, а второй строит таблицу.
[research-compare@3](../../configs/workflows/research_compare_v3.yaml)
принимает эту таблицу и полный отбор наблюдений. В
[примере со статусом документа](../../internal/artifactops/research_table_test.go)
значения `0`, `false` и `"0"` различны. Неизвестный ответ и выход за
границы применимости не дают конкретного прогноза. Только явное
противоречие факту исключает версию. Наблюдения одного происхождения дают
не более одной оценки для класса, включая смешанную оценку. Новая сверка
пересчитывает весь отбор. Сохраняем три операции, пока версии реестра,
прогноза и отбора наблюдений можно выбирать независимо.

**Фиксированный набор** — `select-check → record-observation`. Первая операция выбирает
из уже предложенных проверок. Вторая заново вычисляет решение, проверяет
соответствие измерения выбранной проверке и обновляет набор. При `stop`
добавить наблюдение нельзя. [Сборщик](../../tools/researchcycle/assignment.py)
проверяет точный селектор, а связку показывает
[тестовый Workflow](../../tests/e2e/testdata/research-cycle/repeat-workflow.yaml).
Для `record-observation` подтверждён тестовый сценарий, использование на установках
неизвестно. Пересматривать пару стоит после проверки, что замена сохраняет
порядок выбора, перепроверку решения и защиту от повторного измерения.

**Бинарные прогнозы** — `evaluate-rules → resolve-observations → rank-candidates`. Формат дерева
отличается от общей таблицы, хотя обе используют имя выхода `tree`.
Здесь отдельно моделируются случайная ошибка одного ответа и общая
ошибка источника. Коррелированные ответы нельзя считать независимыми.
Обычная группировка наблюдений не воспроизводит эту модель. Три операции
сохраняют контракты [SOP-R31–R34](../spec/execution/server-operations.md#SOP-R31)
и тестовые примеры. Workflow `research-forecast@1` и `research-frontier@2`
больше не поставляются. До отказа от операций нужны сверка закреплённых
потребителей и решение владельца о судьбе численной модели и проверки
происхождения наблюдений.

**Передача коллекции и выбор в пределах бюджета** — `parameter-to-artifact`, `select-action` и `apply-action-result`.
В [research-simple@5](../../configs/workflows/research_simple_v5.yaml)
и [research-adaptive@5](../../configs/workflows/research_adaptive_v5.yaml)
решение определяет следующую ветвь. Обе версии используют измеритель
`research-measure@3`. Для `research-measure@2` доступны
[research-simple@4](../../configs/workflows/research_simple_v4.yaml)
и [research-adaptive@4](../../configs/workflows/research_adaptive_v4.yaml).

`parameter-to-artifact@1` передаёт точные байты коллекции следующему этапу без
публикации в проект. Получателем может быть и
[фиксированный селектор](../../tests/e2e/testdata/research-collection/selector.yaml).
Для [выбора действия](../../tools/researchcycle/seed_state.py) нужны отдельные
источник, состояние, разрешённые действия и остаток бюджета.
[Workflow research-cycle@2](../../configs/workflows/research_cycle_v2.yaml)
после выбора вызывает одну из двух закреплённых ветвей. `apply-action-result@1`
сверяет ответ с решением и переносит обновлённое состояние в следующий шаг.
Другой допустимый вход использует непосредственно предшествующий результат
`compare-predictions@1` и те же материалы проекта для начального состояния.

Поставляемый Workflow ограничен четырьмя итерациями и завершает цикл
с `abstain`. Для [отдельного режима допуска](../../internal/config/testdata/workflow-call/research-decision.yaml)
автор явно закрепляет одинаковые `evidence`, `calibration` и `origins` на
выборе и завершении. Требуются прогнозы четырёх версий и восемь проверок.
Проверенные условия и ограничения сохраняются вместе с решением.
[Правило SOP-R43](../spec/execution/server-operations.md#SOP-R43) не
принимает импортированные наблюдения как подтверждения. Сама по себе
остановка по бюджету ничего не доказывает.

### Экспорт заметок

- `memory-snapshot@1` экспортирует конкретные заметки, тогда как копирование
  работает с уже доступным файлом. [Проверка с PostgreSQL](../../internal/operations/memorysnapshot/operation_postgres_test.go)
  подтверждает повторное получение исходного снимка после изменения памяти.
  Для удаления нужен учёт отдельно установленных потребителей и решение о
  том, нужен ли явный экспорт.

[Справка по выбору](../../configs/README.md#choose-a-server-operation-in-node-studio)
· [Контракты операций](../spec/execution/server-operations.md)
· [Каталог Workflow](../../configs/README.md)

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

В этой версии удалены операция `audit-report-diff@1` и Workflow
`audit-report-diff@1` и `@2`. Экспорт отчётов сохранён. Перед обновлением
проверьте установленные Workflow, закреплённые версии Audit и Eval, снимки
Run и Stage. Если они ссылаются на удалённые операции, остановите обновление.
[CAT-R78](../spec/configuration/catalog.md#cat-r78) требует строгой проверки
снимков. Сохранённая контрольная сумма не заменяет обработчик.

## Сколько раз операция объявлена в поставке

Срез от 15 декабря 2026 года, граф `6e659e1f2663`. В столбце
«Все» учтены все 136 версий Workflow, в «Последние» — максимальная
числовая версия каждого из 77 имён. Единица подсчёта — один этап с явным
`operation.ref`. В последнем столбце приведён один пример такого этапа.
У строк с нулём там указаны проверки или примеры вне поставляемого каталога.

| Операция | Назначение | Все | Последние | Пример или проверка |
| --- | --- | ---: | ---: | --- |
| `artifact-text-diff@1` | Сравнивает два текста UTF-8 и выдаёт патч. Без `before` объясняет, почему сравнение пропущено. | 18 | 7 | [`artifact-text-diff@2` · transform](../../configs/workflows/artifact_text_diff_v2.yaml) |
| `source-diff@1` | Сравнивает ZIP с исходниками по путям и хешам. Для изменённых текстов строит патч. | 2 | 1 | [`source-diff@2` · transform](../../configs/workflows/source_diff_v2.yaml) |
| `openapi-diff@1` | Сравнивает контракты по HTTP-методу и пути. Без `before` возвращает пустые списки изменений и пояснение. | 10 | 4 | [`openapi-diff@2` · transform](../../configs/workflows/openapi_diff_v2.yaml) |
| `document-merge@2` | Объединяет построчные правки к общей основе. При конфликте сохраняет только отчёт в Run. | 3 | 1 | [`document-merge@3` · merge](../../configs/workflows/document_merge_v3.yaml) |
| `json-merge@1` | Объединяет независимые изменения полей JSON, даже если они на одной строке. Массив сравнивает целиком. | 1 | 1 | [`document-merge-json@1` · merge](../../configs/workflows/document_merge_json.yaml) |
| `document-merge@1` | Объединяет правки без отчёта. При конфликте не создаёт документа. | 1 | 0 | [`document-merge@1` · merge](../../configs/workflows/document_merge.yaml) |
| `document-rebase@1` | Переносит правки из результата Run на выбранную версию документа проекта. Сохраняет отчёт о конфликте. | 3 | 1 | [`document-rebase@2` · rebase](../../configs/workflows/document_rebase_v2.yaml) |
| `document-apply@1` | **Запись в Project.** Принимает проверенный результат, если текущая версия совпадает с выбранной. При конфликте нет замены и отчёта. | 1 | 1 | [`document-apply@1` · apply](../../configs/workflows/document_apply.yaml) |
| `document-validate@1` | Проверяет синтаксис одного JSON или YAML. Отчёт указывает точную версию файла. | 2 | 2 | [`document-merge@4` · validate](../../configs/workflows/document_merge_v4.yaml) |
| `document-compose@2` | Собирает Markdown из смешанной выборки. Включает только `text/markdown` и указывает точные источники. | 1 | 1 | [`document-compose-materials@1` · transform](../../configs/workflows/document_compose_materials.yaml) |
| `document-compose@1` | Собирает Markdown-разделы в порядке имён входов, добавляет оглавление и источники. | 2 | 1 | [`document-compose@2` · transform](../../configs/workflows/document_compose_v2.yaml) |
| `artifact-copy@1` | Создаёт в Run копию точной версии файла с сохранением типа и содержимого. | 6 | 5 | [`artifact-copy@2` · copy](../../configs/workflows/artifact_copy_v2.yaml) |
| `memory-snapshot@1` | Экспортирует выбранные заметки Memory в обычный JSON-файл текущего Run. | 0 | 0 | [пример Memory](../../api/testdata/server-operation-memory-snapshot.json) |
| `artifact-manifest@1` | Перечисляет точные версии, размеры, типы и хеши выбранных файлов. | 13 | 5 | [`artifact-manifest@1` · transform](../../configs/workflows/artifact_manifest.yaml) |
| `artifact-manifest-check@1` | Сверяет полный набор имён, хеши, размеры и типы файлов с отдельным манифестом. | 1 | 1 | [`artifact-archive@3` · verify](../../configs/workflows/artifact_archive_v3.yaml) |
| `artifact-archive@1` | Упаковывает именованные файлы и манифест в ZIP. | 3 | 1 | [`artifact-archive@2` · transform](../../configs/workflows/artifact_archive_v2.yaml) |
| `material-set-merge@1` | Объединяет две выборки материалов без дубликатов, сохраняя исходные ссылки. | 1 | 1 | [`material-set-merge@1` · transform](../../configs/workflows/material_set_merge.yaml) |
| `workspace-overlay-merge@1` | Сводит два состояния рабочего пространства с общей ZIP-основой. Отклоняет конфликтующие изменения. | 1 | 1 | [`workspace-overlay-merge@1` · transform](../../configs/workflows/workspace_overlay_merge.yaml) |
| `analysis-provenance-check@1` | Сверяет исходники и два отчёта с манифестом. Без манифеста возвращает `unverified`. | 5 | 3 | [`analysis-provenance-check@1` · transform](../../configs/workflows/analysis_provenance_check.yaml) |
| `sitemap-openapi-join@1` | Показывает изменения карты по OpenAPI без записи в общую карту. Копии карты и отчёта необязательны. | 2 | 1 | [`sitemap-openapi-reconcile@2` · reconcile](../../configs/workflows/sitemap_openapi_reconcile_v2.yaml) |
| `sitemap-apply-openapi@1` | **Запись в Project.** Обновляет общую карту при совпадении условий. Запись возможна и без выходных файлов. | 1 | 1 | [`sitemap-openapi-apply@1` · apply](../../configs/workflows/sitemap_openapi_apply.yaml) |
| `openapi-prepare-work@1` | Формирует список работ по контракту. Использует строковые параметры и при выборе запросов принимает необязательный JSON `request_values`. | 4 | 2 | [`openapi-prepare-work@1` · prepare](../../configs/workflows/openapi_prepare_work.yaml) |
| `publish-findings@1` | **Запись в Project.** Принимает пару `candidates` и `evidence` либо набор `materials`. Выдаёт сводку без файлов. При остановке уже записанные элементы сохраняются. | 17 | 15 | [`audit-openapi-nuclei-scan@2` · publish](../../configs/workflows/audit_openapi_nuclei_scan_v2.yaml) |
| `research-registry@1` | Фиксирует выбранные версии гипотез из проекта в реестре `registry`. | 2 | 1 | [`research-predict@2` · snapshot](../../configs/workflows/research_predict_v2.yaml) |
| `research-predict@1` | По реестру, словарю, правилам и меню строит общую таблицу прогнозов `tree`. | 2 | 1 | [`research-predict@2` · compute](../../configs/workflows/research_predict_v2.yaml) |
| `research-compare@1` | Сопоставляет таблицу с выбранными наблюдениями проекта, выдаёт `comparison` и рекомендует следующий шаг. | 2 | 1 | [`research-compare@2` · compare](../../configs/workflows/research_compare_v2.yaml) |
| `research-select@1` | Для фиксированного набора `proposals` и стратегии выдаёт решение `decision` о выборе измерения или остановке. | 0 | 0 | [проверка выбора](../../tools/researchcycle/assignment.py) |
| `research-observe@1` | Перепроверяет решение и добавляет измерение `measurement` в обновлённый набор `proposals`. | 0 | 0 | [пример повтора](../../tests/e2e/testdata/research-cycle/repeat-workflow.yaml) |
| `research-forecast@1` | Из реестра, целочисленных правил и меню строит бинарные прогнозы либо явно оставляет вопрос открытым. | 0 | 0 | [пример прогноза](../../api/testdata/research-forecast) |
| `research-prepare@1` | Для бинарного дерева проверяет источники выбранных наблюдений в проекте и разделяет их на `facts` и `evidence`. | 0 | 0 | [проверка отбора](../../internal/artifactops/research_prepare_test.go) |
| `research-frontier@1` | По дереву, фактам и наблюдениям ранжирует варианты с учётом общего шума источника. Результат — `frontier`. | 0 | 0 | [проверка шума](../../internal/artifactops/research_frontier_test.go) |
| `research-input@1` | Сохраняет JSON из строкового параметра `collected` как `handoff/collected` только внутри Run. | 0 | 0 | [передача коллекции](../../tools/researchcycle/assignment.py) |
| `research-next@1` | Выбирает разрешённое действие или останавливает цикл. Проверяет достаточность доказательств, если автор явно включил правило. | 8 | 4 | [`research-cycle@1` · check и exhausted](../../configs/workflows/research_cycle.yaml) |
| `research-update@1` | Применяет результат выбранного действия или загружает наблюдения из сравнения проекта. Сохраняет точную ревизию состояния в Run. | 7 | 3 | [`research-cycle@1` · update](../../configs/workflows/research_cycle.yaml) |

Из **34** операций в поставке используются **27**. На них ссылаются
**119 этапов** в 70 версиях Workflow. В последних версиях используются
**26 операций** на 66 этапах в 38 Workflow. Только первая версия `document-merge` вызывает `document-merge@1`.

### Как выбрать проверку

- Для сборки разделов из одной смешанной выборки выберите
  [`document-compose-materials@1`](project-workflows.md#assemble-markdown-from-a-mixed-selection).
  Передайте `materials`. Сервер проверит всю выборку и включит только
  `text/markdown`. Если нужны два или три раздела в заданном вручную порядке,
  используйте Workflow `document-compose@2` с именованными входами.

- [`artifact-archive@3`](../../configs/workflows/artifact_archive_v3.yaml)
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

## Почему сохранены разные операции Research

**Общий путь для новых задач** — `registry → predict → compare`.
В [research-predict@2](../../configs/workflows/research_predict_v2.yaml)
первый шаг фиксирует отбор из проекта, а второй строит таблицу.
[research-compare@2](../../configs/workflows/research_compare_v2.yaml)
принимает эту таблицу и полный отбор наблюдений. В
[примере со статусом документа](../../internal/artifactops/research_table_test.go)
значения `0`, `false` и `"0"` различны. Неизвестный ответ и выход за
границы применимости не дают конкретного прогноза. Только явное
противоречие факту исключает версию. Наблюдения одного происхождения дают
не более одной оценки для класса, включая смешанную оценку. Новая сверка
пересчитывает весь отбор. Сохраняем три операции, пока версии реестра,
прогноза и отбора наблюдений можно выбирать независимо.

**Фиксированный набор** — `select → observe`. Первая операция выбирает
из уже предложенных проверок. Вторая заново вычисляет решение, проверяет
соответствие измерения выбранной проверке и обновляет набор. При `stop`
добавить наблюдение нельзя. [Сборщик](../../tools/researchcycle/assignment.py)
проверяет точный селектор, а связку показывает
[тестовый Workflow](../../tests/e2e/testdata/research-cycle/repeat-workflow.yaml).
Для `observe` подтверждён тестовый сценарий, использование на установках
неизвестно. Пересматривать пару стоит после проверки, что замена сохраняет
порядок выбора, перепроверку решения и защиту от повторного измерения.

**Бинарные прогнозы** — `forecast → prepare → frontier`. Формат дерева
отличается от общей таблицы, хотя обе используют имя выхода `tree`.
Здесь отдельно моделируются случайная ошибка одного ответа и общая
ошибка источника. Коррелированные ответы нельзя считать независимыми.
Обычная группировка наблюдений не воспроизводит эту модель. Три операции
сохраняют контракты [SOP-R31–R34](../spec/execution/server-operations.md#SOP-R31)
и тестовые примеры. Workflow `research-forecast@1` и `research-frontier@2`
больше не поставляются. До отказа от операций нужны сверка закреплённых
потребителей и решение владельца о судьбе численной модели и проверки
происхождения наблюдений.

**Передача коллекции и выбор в пределах бюджета** — `input`, `next` и `update`.
Первая операция передаёт точные байты коллекции следующему этапу без
публикации в проект. Получателем может быть и
[фиксированный селектор](../../tests/e2e/testdata/research-collection/selector.yaml).
Для [выбора действия](../../tools/researchcycle/seed_state.py) нужны отдельные
источник, состояние, разрешённые действия и остаток бюджета.
[Workflow research-cycle@1](../../configs/workflows/research_cycle.yaml)
после выбора вызывает одну из двух закреплённых ветвей. `research-update@1`
сверяет ответ с решением и переносит обновлённое состояние в следующий шаг.
Другой допустимый вход использует непосредственно предшествующий результат
`research-compare@1` и те же материалы проекта для начального состояния.

Поставляемый Workflow ограничен четырьмя итерациями и завершает цикл
с `abstain`. Для [отдельного режима допуска](../../internal/config/testdata/workflow-call/research-decision.yaml)
автор явно закрепляет одинаковые `evidence`, `calibration` и `origins` на
выборе и завершении. Требуются прогнозы четырёх версий и восемь проверок.
Проверенные условия и ограничения сохраняются вместе с решением.
[Правило SOP-R43](../spec/execution/server-operations.md#SOP-R43) не
принимает импортированные наблюдения как подтверждения. Сама по себе
остановка по бюджету ничего не доказывает.

### Ещё две операции с редкими ссылками

- `memory-snapshot@1` экспортирует конкретные заметки, тогда как копирование
  работает с уже доступным файлом. [Проверка с PostgreSQL](../../internal/operations/memorysnapshot/operation_postgres_test.go)
  подтверждает повторное получение исходного снимка после изменения памяти.
  Для удаления нужен учёт отдельно установленных потребителей и решение о
  том, нужен ли явный экспорт.
- `document-merge@1` имеет поставляемого потребителя. Подмена на `@2`
  изменила бы состав обязательных результатов и поведение при конфликте.
  Оставляем точную версию вплоть до отдельного решения по первому Workflow
  и сохранённым ссылкам. [Проверка с PostgreSQL](../../internal/operations/transform/module_postgres_test.go)
  охватывает исходный контракт слияния.

[Справка по выбору](../../configs/README.md#choose-a-server-operation-in-node-studio)
· [Контракты операций](../spec/execution/server-operations.md)
· [Каталог Workflow](../../configs/README.md)

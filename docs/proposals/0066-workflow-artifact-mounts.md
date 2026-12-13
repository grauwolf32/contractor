# Как Workflow предоставляет агентам артефакты в workspace

**Реализованы два сценария, 13 декабря 2026 года.**
[likec4-from-materials@1](../../configs/workflows/likec4_from_materials.yaml)
строит диаграмму и обновляет пояснения по одному Markdown-файлу.
Можно приложить готовую модель LikeC4 и набор справочных материалов.
ZIP с исходниками не требуется.

[openapi-from-materials@1](../../configs/workflows/openapi_from_materials.yaml)
собирает OpenAPI из исходников и выбранных материалов. Для запуска нужен ZIP.
Отчёты, требования, схема и исходный OpenAPI необязательны. Новый Workflow
можно настроить в Studio в секции Workspace или описать в YAML.

```mermaid
flowchart LR
    pins["StageContext<br/>точные версии входов"]
    pins -->|sources| zip["ZIP"]
    pins -->|files| files["Markdown, текст, JSON, YAML<br/>PNG и JPEG"]
    pins -->|documents| seed["Исходный OpenAPI"]
    zip --> src["Дерево исходников"]
    src --> fs["ls · glob · grep<br/>read_file · view_image"]
    files --> fs
    seed --> doc["Сессия openapi@1"]
    fs --> worker["Worker"]
    worker -->|чтение и правки по частям| doc
    src -->|проверка покрытия| doc
    doc --> out["Результат openapi"]
```

## Пример работы

При сборке OpenAPI агент видит исходники в корне workspace и отчёт о
зависимостях в `.materials/dependencies.md`. Он ищет код через `grep` и
открывает отчёт через `read_file`. Редактируемый OpenAPI доступен через
`get_openapi_info`, `get_openapi_path` и операции изменения документа.
Его исходный YAML, выделенная копия и временные файлы отсутствуют в
workspace, в сообщении модели и в выдаче общих инструментов чтения.

Если маршрут модели поддерживает изображения, `view_image` передаёт
картинку отдельным вложением. Иначе агент получает размеры и причину,
почему изображение недоступно. Markdown и другие текстовые материалы
читаются постранично. В кодовые доказательства и выгрузку изменений
workspace эти файлы не попадают.

## Кто выбирает доступ

Автор Stage выбирает привязки и пути. В первой версии это один Worker
с `passthrough@1`. Для другого набора прав нужен отдельный Stage.
[Контракт Workflow](../spec/configuration/workflows.md) ограничивает
состав инструментов. Попытка подключить `read_artifact` или
`read_openapi_document` отклоняется ещё при проверке конфигурации.

Фрагмент Stage с отчётом и диаграммой из входов Run

```yaml
context:
  artifacts:
    source: {namespace: inputs, name: source, required: true}
    dependencies: {namespace: inputs, name: dependency_report, required: false}
    architecture: {namespace: inputs, name: architecture, required: false}
    baseline: {namespace: inputs, name: existing_openapi, required: false}
  workspace:
    mode: overlay
    sources:
      - {artifact: source, target: ""}
    files:
      - {artifact: dependencies, target: .materials/dependencies.md}
      - {artifact: architecture, target: .materials/architecture.png}
  documents:
    - {artifact: baseline, toolset: openapi@1, target: openapi}
```

`sources` распаковывает ZIP. `files` задаёт путь к отдельному файлу
только для чтения. Можно объявить до 32 файлов. Даже если отчёта нет,
путь зарезервирован, чтобы одноимённый файл из ZIP не подменил отчёт.
`documents` задаёт отдельную рабочую копию в пространстве имён Worker.
Вместо специального имени входа можно использовать любой объявленный
алиас, здесь это `baseline`.

## Что происходит при повторном запуске Worker

```mermaid
flowchart TD
    start["Подготовка allocation"] --> check{"Доступен текущий<br/>результат openapi?"}
    check -->|Да| resume["Продолжить с последней правки"]
    check -->|Точно отсутствует| has{"Есть закреплённый исходник?"}
    check -->|Ошибка чтения| fail["Остановить подготовку"]
    has -->|Да| copy["Скопировать точную версию"]
    copy -->|Версия недоступна| fail
    has -->|Явно отсутствует| create["Создать документ OpenAPI 3.0.3"]
    resume --> work["Читать и изменять по частям"]
    copy -->|Успех| work
    create --> work
    work --> verify["Проверить покрытие и последнюю версию"]
    verify -->|Есть замечания| work
    verify -->|Готово| result["Опубликовать результат"]
```

При конфликте записи `load_openapi` перечитывает текущий результат.
Выбрать другой документ во время работы нельзя. Исходная версия
остаётся в ArtifactStore. При завершении allocation Runtime освобождает
файлы и сессию. Детали закрепления версий и проверок описаны в
[Workspace](../spec/tools/workspace.md#mounted-materials-and-prepared-documents)
и [Toolsets](../spec/tools/toolsets.md).

## Диаграмма и редактируемые заметки без ZIP

Вход `draft` виден под именем `notes.md`. В Studio каталог
связывают с входом `materialSet: true`. После проверки доступа
Server закрепляет версии выбранных материалов в Run. Имя каждого файла
содержит идентификатор материала и расширение по типу содержимого.
Например, для Markdown путь имеет вид `references/material-<хеш>.md`.
Агент находит имена через `ls` или `glob`.

```mermaid
flowchart LR
    draft["draft · Markdown"] --> notes["notes.md"]
    selected["references · набор"] --> folder["references/ · только чтение"]
    folder -->|read_file или view_image| agent["Worker"]
    notes -->|read_file| agent
    agent -->|save_file| saved["builder/revised"]
    saved -->|Подтверждённая версия| notes
    seed["existing_likec4 или пустой документ"] --> session["Сессия likec4@1"]
    agent -->|append_likec4 и replace_likec4| session
    session -->|check_likec4_views| result["builder/architecture"]
```

Фрагмент Stage из [примера](../../configs/workflows/likec4_from_materials.yaml)

```yaml
context:
  artifacts:
    draft: {namespace: inputs, name: draft, required: true}
    references: {namespace: inputs, name: references, required: false}
    baseline: {namespace: inputs, name: existing_likec4, required: false}
  workspace:
    mode: overlay
    sources: []
    files:
      - {artifact: draft, target: notes.md, output: revised}
    sets:
      - {artifact: references, target: references}
  documents:
    - {artifact: baseline, toolset: likec4@1, target: architecture}
```

Поле `output` указывает на результат Stage. Для `revised` нужно объявить
`from: {namespace: builder, name: revised}`. Вызов `save_file` передаёт
полный текст. После подтверждения ArtifactStore следующая команда
`read_file` увидит новую версию. При конфликте агент получит
`document_changed`. Новая сессия продолжит работу с последней сохранённой
версии. Исходный `draft` останется прежним.

## Границы доступа

Профиль ограничивает способы доступа к привязке. Он не распознаёт копии
тех же данных внутри предоставленного пользователем ZIP или отчёта.
Опубликованные Workflow сохраняют свой набор инструментов. Для работы
с отдельными файлами и закрытым документом выбирают новую версию явно.
Редактировать можно отдельные обязательные текстовые файлы с явно
объявленным результатом. Изображения и все файлы наборов доступны для
чтения. Лимит составляет 32 отдельных файла и суммарно 32 элемента наборов.
Для каждой сессии документа выбирают один профиль, OpenAPI или LikeC4.

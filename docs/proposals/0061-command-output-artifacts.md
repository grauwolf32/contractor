# Большие выводы команд: краткое наблюдение и точные артефакты

Статус: **предложение**, 2026-12-09. Авторизация пользователя: подробно
оформить функциональные заимствования из Decepticon. Реализация и изменение
нормативных контрактов этим документом не разрешаются и не выполняются.

## 1. Результат для пользователя

Worker запускает проверку, получает короткое читаемое наблюдение и, если вывод
длинный, ссылки на точные stdout/stderr. Исследователь может открыть строку,
которая не попала в preview, проверить исходные байты и сослаться на них как
на evidence. Модель не расходует контекст на сотни одинаковых строк.

Минимальный сценарий: сканер выдаёт 500 KiB stdout, важная диагностическая
строка находится после первых 32 KiB. Команда завершается в действующем
лимите. В tool observation остаётся ограниченный preview; полный захваченный
stdout сохраняется обычным Run Artifact и читается существующим механизмом
артефактов. Ссылка закрепляет конкретную ревизию, а не изменяемый «последний лог».

Это полезно независимо от [аналитики цепочек](0062-evidence-backed-attack-paths.md):
цепочки могут ссылаться на такие материалы, но не требуют этой функции.

## 2. Что уже существует

Проверенная база Contractor: `309cdd94b281314c52125370fea39d74a8b08e00`.

| Участок | Текущее поведение | Следствие |
| --- | --- | --- |
| [EXE-R67–R71](../spec/tools/code-execution.md#EXE-R67) | Structured observation, недоверенный текст, конкурентное чтение stdout/stderr, ограниченный preview | Не нужен новый формат неструктурированных status-маркеров |
| [command.py](../../runtime/src/contractor_runtime/sandbox/podman/command.py) | `_Capture` считает байты до усечения и хранит preview; хвост не сохраняется | Увеличить только читательский лимит недостаточно: отброшенных байтов уже нет |
| [settings.py](../../runtime/src/contractor_runtime/sandbox/podman/settings.py) | Preview 32 KiB на поток; hard limit 1 MiB суммарно | Первый срез сохраняет hard limit, не превращает вывод в бесконечный лог |
| [lifecycle_backend.py](../../runtime/src/contractor_runtime/sandbox/podman/lifecycle_backend.py) | Owner декодирует preview с replacement; CompletionGate независимо подтверждает завершение | Сохранение байтов должно происходить до декодирования; публикация не доказывает завершение команды |
| [owner.py](../../runtime/src/contractor_runtime/sandbox/podman/owner.py) | Приватный framed RPC, предел сообщения 16 MiB, отдельный health channel | Нельзя незаметно отправить несериализуемые `bytes` в существующий JSON RPC |
| [EXE-R89–R90](../spec/tools/code-execution.md#EXE-R89) | Durable outputs публикуются явно обычными Run Artifact grants до fence | Автоматическое сохранение вывода — намеренное расширение контракта, а не уже существующая гарантия |

Sandbox ownership, guardian, остановка потомков и fencing остаются у
существующих владельцев. Поддержка PTY, интерактивного stdin, фоновых сессий
или tmux в этот proposal не входит.

## 3. Что берём из Decepticon

Источник: [`bash.py` на фиксированном commit](https://github.com/BitterSecurity/Decepticon/blob/a3fa57b60a23b47c17afd15adfd63a49b78bb032/packages/decepticon/decepticon/tools/bash/bash.py).
В нём есть очистка ANSI, сжатие повторяющихся строк, inline-порог 15 000
символов и выгрузка длинного текста в `.scratch` с коротким head/tail.

Берём **разделение короткого наблюдения и доступного полного материала**.
Не копируем реализацию буквально:

- Decepticon сначала санитизирует/сжимает текст, затем выгружает его.
  Такой файл уже не является исходными байтами команды.
- Группировка по первым символам строк может скрыть различие между
  одинаковыми на вид результатами. Она непригодна как единственный evidence.
- `.scratch` с очисткой по времени не заменяет Contractor ArtifactStore,
  точные ссылки, права чтения и lifecycle Audit/Run.
- В upstream при ошибке upload возможен возврат длинного текста. У нас
  ошибка сохранения не должна отменять ограничение tool observation.

## 4. Рекомендуемое решение и более простой вариант

**Рекомендация:** opt-in retention в versioned Workflow/tool configuration.
При выделении allocation Server выдаёт обычную ограниченную область записи
Run Artifacts для command output. Модель не выбирает произвольный Project,
Run или путь назначения. Runtime публикует bounded bytes после команды,
до fence; tool observation содержит статус публикации и exact refs.

Более простой вариант: оставить существующее поведение и поручать Worker
направлять вывод в файл sandbox с последующей явной публикацией. Это дешевле
по реализации, но требует shell-redirection/дополнительных вызовов, зависит
от дисциплины модели и не возвращает уже потерянный вывод. Подходит как
временная практика, но не даёт обещания минимального сценария из §1.

Не рекомендуется хранить логи в новом сервисе или обходить Artifact grants
через привилегированный host uploader. Это добавляет второго владельца
доступа, quota, retention и удаления без продуктовой необходимости.

## 5. Путь данных и владельцы

1. **Admission.** Runtime проверяет конфигурацию retention, наличие grant,
   остаток квоты и deadline. При обязательном retention и недоступной записи
   команда не стартует; при best-effort действует явно выбранный режим.
2. **Capture у host owner.** `_Capture` параллельно дренирует оба потока.
   Он считает все доставленные байты и сохраняет bounded prefix каждого
   потока в пределах общего capture budget. Hard limit продолжает вызывать
   существующую остановку allocation. Команда не управляет capture status.
3. **Независимый исход выполнения.** CompletionGate, guardian и остановка
   определяют status/exitCode. Содержимое `DONE`, JSON или ANSI в stdout
   не участвует в протоколе управления.
4. **Передача Runtime.** Внутренний RPC получает строго ограниченные
   base64-поля raw stdout/stderr и счётчики; preview остаётся производным.
   Декодер проверяет размер до выделения больших буферов и после base64.
   Это изменение приватного контракта; raw bytes не добавляются в public
   observation. Base64 — транспорт, не защита данных.
5. **Публикация.** `ExecCommandTool` через общий Artifact client пишет два
   обычных Run Artifacts с media type `application/octet-stream` и небольшой
   manifest с происхождением, digest и completeness. Пустой поток не требует
   отдельного blob. Имена и exact refs собирает Runtime из trusted invocation
   identity; модель видит локальные handles.
6. **Наблюдение.** Runtime строит безопасный preview и ограниченную сводку;
   отдельно возвращает результат команды и результат сохранения. Далее
   используются обычные инструменты чтения артефактов и evidence intake.

В первом срезе байты живут только в ограниченной памяти owner/Runtime и в
ArtifactStore после публикации. Host spool, новый mount, download URL,
отдельный log registry и экспорт целого workspace не нужны. При crash до
публикации допускается потеря несохранённого capture; durable-on-crash
гарантия здесь не обещается.

## 6. Ограничения и точность

Следующие числа — **предлагаемые пределы**, кроме уже действующих preview
и hard output limit. Их утверждают в owning spec при реализации.

| Объект | Предлагаемый предел | Поведение на границе |
| --- | --- | --- |
| Raw stdout + stderr одной команды | 1 MiB combined | Сохраняется только полученный bounded prefix; hard output overflow остаётся ошибкой выполнения |
| Preview | Существующие 32 KiB на поток | Truncated означает пропуск байтов из preview, даже если raw сохранён полностью |
| Retained output на allocation | 16 MiB и 64 retained invocations | Admission резервирует квоту; новый запуск с required retention отклоняется до выполнения при исчерпании |
| Manifest одной команды | 8 KiB | Строгий небольшой формат; полный текст команды/окружения не дублируется |
| Обогащение observation | До 8 KiB metadata сверх текущих preview | Никакого fallback на inline raw при ошибке upload |
| Повтор записи | Общая bounded exact-byte reconciliation | Повторяются те же байты и identity, не сама команда |

16 MiB — рабочий стартовый budget для многих небольших проверок, не
измеренный production optimum. Quota резервируется до старта и учитывает
manifest/артефакты по правилам ArtifactStore; общие platform quotas также
действуют. Допускается меньшее значение конфигурации. Неиспользованная
резервация освобождается, уже сохранённые данные не исчезают при её возврате.

Счётчик `observedBytes` обозначает доставленные capture байты, а не объём,
который программа намеревалась записать. При принудительной остановке хвост
может быть недоставлен. `storedBytes <= observedBytes`; при overflow байты
за пределом capture budget не сохраняются. Нельзя называть prefix полным
логом. Отдельно фиксируются `streamClosed`, `captureComplete`,
`previewTruncated` и причина остановки.

Порядок байтов внутри stdout и stderr сохраняется. Общего точного порядка
между потоками не обещаем: у двух pipe нет надёжного исходного total order.
Первый срез не создаёт «восстановленный терминал» из перемешанных строк.

## 7. Форма результата

Ниже концептуальное расширение, **не готовый wire schema**. Существующие
status, exitCode, stdout/stderr и truncation flags сохраняют смысл. Exact
ArtifactRef используется в его общем формате, а не как новая строковая схема.

```json
{
  "execution": {"status": "completed", "exitCode": 0},
  "capture": {
    "stdout": {"observedBytes": 512000, "storedBytes": 512000, "complete": true},
    "stderr": {"observedBytes": 0, "storedBytes": 0, "complete": true}
  },
  "retention": {
    "state": "stored",
    "manifestHandle": "command-output-7",
    "streamHandles": {"stdout": "command-output-7-stdout"}
  },
  "display": {"normalization": "plain-v1", "compaction": "none"}
}
```

Manifest закрепляет точные stream refs/digests, trusted Run/allocation/tool
invocation provenance, причину неполноты, фактические размеры и версию
нормализации. Команда и env могут содержать secrets: полные значения не
добавляются в имена, метрики, manifest или ошибки. Provenance ссылается на
существующую запись вызова с действующим доступом.

## 8. Preview и обработка повторов

Raw сохраняется до преобразований. Производный plain preview декодирует
UTF-8 с replacement, удаляет управляющие терминальные последовательности
bounded parser-ом, не интерпретирует HTML и показывает явные маркеры пропуска.
Неограниченный regex на произвольном бинарном потоке для этого не нужен.

Первая поставка: текущий prefix и безопасная нормализация, без эвристического
сжатия. Следующий небольшой срез может сжимать **только точные соседние
повторы одинаковых строк**, сохраняя количество и диапазоны raw offsets.
Изменённая хотя бы одним байтом строка остаётся отдельной. Head/tail допускается
как дополнительный preview с явным пропуском середины, не как доказательство
отсутствия находок. Идентификаторы/digests считаются по raw, а не по preview.

## 9. Ошибки, отмена и повторная доставка

| Событие | Предлагаемый исход |
| --- | --- |
| Retention не включён | Текущее поведение; observation явно не обещает полный доступный лог |
| Нет write grant при required retention | Admission error до запуска, без target-side effect |
| Нет grant при best-effort | Запуск только если режим явно выбран; `retention=unavailable`, bounded preview |
| Storage отказал после команды | Сохраняется исход команды; `retention=failed`, нет выдуманного ref; команду не повторять |
| PUT принят, acknowledgement потерян | [Общая exact-byte reconciliation](../../runtime/src/contractor_runtime/toolsets/common/artifact_write.py), тот же target/bytes; не новый лог и не повтор target activity |
| Не удалось подтвердить публикацию | `retention=unknown`; отсутствие ack не доказывает отсутствие blob |
| Опубликован только один stream | Manifest и observation указывают частичную публикацию; второй поток не считается сохранённым |
| Output limit/timeout | Существующий stop/join; bounded capture помечен partial; exitCode не сочиняется |
| Allocation fenced/cancelled | Новых PUT после fence нет. Уже полученные exact refs сохраняются; неподтверждённые записи обрабатывает общий owner lifecycle |
| Runtime/owner crash до PUT | Несохранённые байты потеряны; повтор команды только как новая явно спланированная проверка |

Required retention означает проверенную возможность и квоту перед стартом,
но не транзакцию «target action + ArtifactStore». После side effect потеря
storage не откатывает исполнение и не даёт права запустить его ещё раз.
Публикация укладывается в существующий deadline, не продлевает lease и не
задерживает fencing. Общий result assembly сообщает gap сохранения.

## 10. Доступ, удаление и недоверенный контент

Полный вывод может содержать персональные данные, токены и вредоносный текст.
Raw — обычный защищённый evidence Artifact; разрешение читать preview не
должно автоматически расширять права на другой Run/Project. UI экранирует
HTML и управляющие символы, не загружает ссылки и изображения из stdout.

Не вводим безусловную маскировку raw: тогда digest уже не доказывает исходные
байты. Для экспорта при необходимости создаётся отдельный redacted derivative
с явной связью с оригиналом и действующими политиками доступа. Метрики —
размеры, duration, коды и состояния; без содержимого stdout/stderr.

Run owns опубликованные outputs; Audit удерживает выбранный exact материал
существующим hold lifecycle. Manifest и stream refs учитываются общим
retention/deletion механизмом. Исчезновение sandbox не удаляет принятую
evidence; удаление Run/Project не оставляет host scratch или новую cleanup
очередь. Политику раскрытия ссылок проверяют и при последующем чтении.

## 11. Срезы реализации и проверка

1. **Вертикальный сценарий §1.** Обновить EXE-R67–R71, EXE-R89–R90,
   LIFE-EXE-3, общий лимит/ошибки и private owner contract. Добавить bounded
   raw capture, транспорт и обычную публикацию. Проверить реальным ArtifactStore
   и owner path: точные байты после preview, независимый exit/stop, доступ по ref.
2. **Failure/lifecycle.** Quota admission, ambiguous PUT, partial publication,
   cancellation/fence, timeout/overflow, crash до публикации и Run/Audit deletion.
   Required/best-effort режимы должны быть проверены как разные договоры.
3. **Читаемость.** ANSI/control escaping; при подтверждённой потребности —
   точные повторы и raw offsets. Не добавлять shell sessions под видом preview.

Обязательные кейсы: invalid UTF-8 round-trip raw; одновременно заполненные
stdout/stderr; редкая строка после 32 KiB; длинная строка без newline; output
ровно на hard limit и выше; секрет в выводе отсутствует в telemetry; spoofed
status-маркеры; ошибочный decode/oversized owner RPC; нет replay команды при
ack loss; 65-я retention reservation не запускает required-команду; отсутствие
retention не меняет базовый путь. Тесты используют pseudo-конфигурации.

Измерить peak memory при четырёх allocation slots и копировании/base64,
размер owner RPC, overhead ArtifactStore и token savings на повторяющемся
выводе. Это измерения будущей реализации, не уже полученные результаты.

Критерий готовности: важные байты из §1 доступны по exact ref, preview bounded,
target effect не повторяется из-за хранения, а без retention обычный Run
работает независимо. Этот proposal не объявляет проверки реализации пройденными.

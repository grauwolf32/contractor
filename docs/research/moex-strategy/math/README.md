# Офлайн-образ math@2 для Python, Lean и Sage

17 декабря 2026 года проверили на `gw-home` в отдельном rootless Podman.
Образ остался в локальном хранилище для последующих опытов на Linux amd64.
Селектор на демо пока не опубликован. Действующие настройки, образы Python
и `math@1` остались прежними.

| Что закреплено | Значение |
|---|---|
| Базовый `math@1` | `localhost/contractor-math@sha256:9668496882f4c5d944efc8e51e0e0477eba9cdf6802fc80996efad563abdcc10` |
| Кандидат `math@2` | `localhost/contractor-math-data@sha256:43c71211319363068d29ed5c9ba032bb145cae2a45eb5fe70b138ba646ea1ed5` |
| Среда | Linux amd64, Podman 6.2.0, OCI platform manifest |
| Инструменты | CPython 3.13.18, Lean 4.24.0 со Std, SageMath 9.5 с отдельным Python 3.11 |
| Размер по `podman image inspect` | 5 370 535 871 → 5 794 087 235 байт |
| Повторное использование | Все 9 слоёв базы, один дополнительный слой, 423 551 364 байта разницы. `podman system df -v` показал 423,6 МБ уникальных данных |
| Набор колёс | 11 файлов, 128 912 974 байта до установки, без копии колёс в образе |

## Использование

Для таблиц и ML вызывайте `python3`. Модуль `sklearn` входит в пакет
`scikit-learn`. Обёртка `sage -python` сохраняет старое окружение Sage.
Runtime очищает переменные образа. Для расчёта на одном потоке укажите их
в команде до импорта библиотек.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -m lab.run
```

В [проверке](../../../../runtime/tests/fixtures/math-data/project/probe.py)
эти переменные устанавливаются в самом скрипте. Для PyArrow заданы
`set_cpu_count(1)` и `set_io_thread_count(1)`, для обучения — `n_jobs=1`.
Ограничения контейнера действуют на весь процесс и дочерние программы.
Команда не загружает зависимости.

## Воспроизведение сборки

На Linux amd64 используйте отдельный рабочий каталог и учётную запись
rootless Podman с установленной точной базой из [G50](../../lean-sage-20261216/environment.md).
Понадобятся Python 3 с pip для получения колёс и доступ к PyPI только на
этапе подготовки. Команды выполняются из корня репозитория.

```sh
set -eu
study=docs/research/moex-strategy
wheels=$(mktemp -d)
python3 -m pip --isolated download --no-cache-dir --disable-pip-version-check \
  --python-version 3.13 --abi cp313 --implementation cp \
  --platform manylinux_2_28_x86_64 --only-binary=:all: --no-deps \
  --require-hashes -r "$study/math/requirements.txt" -d "$wheels"
sh "$study/math/build.sh" "$wheels"
MATH_IMAGE=$(podman image inspect localhost/contractor-math-data:v584 \
  --format 'localhost/contractor-math-data@{{.Digest}}')
sh "$study/check_math_image.sh" "$MATH_IMAGE"
```

[Скрипт](build.sh) отказывается заменять существующий тег и требует 32 ГиБ
свободного места в хранилище. [Containerfile](Containerfile) монтирует
выделенный каталог колёс только на время сборки, проверяет SHA-256 по
[списку зависимостей](requirements.txt) и выполняет `pip check` без сети.
Подготовка использовала `uv pip compile --python-platform x86_64-manylinux_2_36
--python-version 3.13 --only-binary=:all:` для пяти основных пакетов и
SHA-256 из метаданных выбранных релизов PyPI. При повторе используйте уже
закреплённые версии. Сравните фактический digest сборки с таблицей.
Иной digest требует новой версии окружения и повторной проверки.

### Версии и лицензии

| Пакет | Версия | Лицензия по метаданным и файлам поставки |
|---|---|---|
| NumPy | 2.5.5 | BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0 |
| SciPy | 1.18.1 | BSD-3-Clause и уведомления о включённых библиотеках |
| pandas | 3.1.2 | BSD-3-Clause |
| PyArrow | 26.0.1 | Apache-2.0, включая NOTICE.txt |
| scikit-learn | 1.10.0 | BSD-3-Clause |
| joblib | 1.6.0 | BSD-3-Clause |
| cloudpickle | 3.1.3 | BSD-3-Clause |
| narwhals | 2.31.0 | MIT |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| threadpoolctl | 3.8.0 | BSD-3-Clause |
| tzdata | 2026.6 | Apache-2.0 |

В образе остаются оригинальные тексты и уведомления поставщиков, включая
условия для вложенных библиотек. Для новых колёс смотрите
`/usr/local/lib/python3.13/site-packages/*.dist-info/licenses/` и
`scipy-*.dist-info/LICENSE.txt`. Сохраняйте эти файлы и уведомления базового
образа при переносе. Версии и лицензии относятся к этой сборке.

## Как проверяли

[Общая тестовая конфигурация](../../../../runtime/tests/fixtures/math-data/operator)
содержит селекторы и обычный этап `podman@1` в режиме `direct`.
[Загрузчик Go](../../../../internal/config/podman_math_data_test.go) проверяет
снимок Workflow и точный digest при восстановлении. В тесте Python задание
из тех же файлов получает реальный AllocationService с локальным workspace,
ADK Worker и штатным контролем Podman. Модель и хранилище артефактов заменены
детерминированными участниками теста. Запрос к реестру образов приводит
к провалу проверки. Хост не запускает код из архива.

Тестовый Parquet содержит шесть синтетических строк. Чтобы воспроизвести его
в пустом каталоге с PyArrow 26.0.1, выполните следующий код.

```python
import pyarrow as pa
import pyarrow.parquet as pq

data = pa.table({"x": [0, 1, 2, 3, 4, 5], "y": [2, 5, 8, 11, 14, 17]})
pq.write_table(data, "input.parquet", compression=None)
```

Worker проверил чтение и запись Parquet через pandas, норму вектора
`[3, 4]` в SciPy и линейную регрессию. После обучения на четырёх первых
строках прогнозы совпали с двумя отложенными значениями 14 и 17. Lean
проверил равенство с импортом Std, Sage вычислил `17² = 289`. Оба запуска
вернули отдельные отчёты через `write_artifact`. Неизвестный digest
был отклонён до выделения среды с `sandbox_unavailable`.
Прежние Python и `math@1` успешно повторили свои проверки дважды,
включая 99 наборов ответов и доказательство G50A.

Для повтора сначала подготовьте каталог с тремя файлами G50, как в
[инструкции Runtime](../../../../runtime/PODMAN.md#two-installed-environments).
Используйте [report-a.json](../../lean-sage-20261216/report-a.json) под
именем `report.json`. Запускайте на свободном Linux amd64 с тремя
установленными образами. Без переменных с образами и ответом G50 проверки
Podman будут пропущены.

```sh
go test -count=1 ./internal/config -run '^TestPodman(SandboxEnvironmentIsSnapshotAuthority|MathDataStage)$'
export CONTRACTOR_TEST_PODMAN_IMAGE=localhost/contractor-agent-supervisor@sha256:faea9fa41ec757ad3c18bf3a947409692f2fcc374a87c1d209185175b0d215ca
export CONTRACTOR_TEST_PODMAN_MATH_IMAGE=localhost/contractor-math@sha256:9668496882f4c5d944efc8e51e0e0477eba9cdf6802fc80996efad563abdcc10
export CONTRACTOR_TEST_PODMAN_REPLAY=/absolute/path/to/g50-replay
export CONTRACTOR_TEST_PODMAN_MATH_DATA_IMAGE="$MATH_IMAGE"
cd runtime
uv sync --locked
uv run --locked pytest --capture=tee-sys tests/test_podman_environment_replay.py \
  tests/test_podman_math_data.py tests/test_podman_workflow.py
```

В таблице один запуск каждой разновидности на установленном образе.
Первый включает проверку среды после запуска владельца Runtime.
Во втором используется уже проверенный образ, контейнер создаётся заново.
Время скачивания и старт Runtime сюда не входят. Пик считан внутри
контейнера из cgroup v2 `memory.peak` после вычислений.

| Состояние | До готовности образа | Подготовка Worker | Вызов Worker | Пик, байт |
|---|---:|---:|---:|---:|
| Первый запрос | 5 517 мс | 1 047 мс | 6 498 мс | 1 178 030 080 |
| Повтор | 0 мс с округлением | 971 мс | 6 541 мс | 1 178 279 936 |

Это проверка совместимости на двух CPU и с лимитом 2 ГиБ. Нагрузку
исторического расчёта, перенос из удалённого реестра, другие архитектуры
и одновременную работу нескольких исследователей здесь не измеряли.

## Публикация на демо и откат

1. До развёртывания проверьте доступность точного образа для пользователя
   Runtime и возможность повторить текущие задания. Пример
   [политики](../../../../runtime/tests/fixtures/math-data/image-policy.json)
   рассчитан на локальное хранилище с тремя установленными образами,
   файловую систему до 1 ТиБ и запас 4 ГиБ. Перед импортом нужны суммарные
   пределы сжатого образа, распаковки и резерва. Имена `localhost` в этой
   проверке предполагают локальную установку. Для загрузки при отсутствии
   образа нужен одобренный HTTPS-реестр с тем же манифестом и слоями.
2. Перенесите только запись `math@2` из
   [примера каталога](../../../../runtime/tests/fixtures/math-data/operator/sandbox-environments.json)
   в операторский каталог и соответствующую запись в частную политику Runtime.
   Сохраните все имеющиеся селекторы, bootstrap-образ и прежние привязки.
   При занятом имени с другим digest выделите новую версию. Обновите lock
   и проверьте каталог по [инструкции](../../../../runtime/PODMAN.md#selected-environments).
3. В согласованное окно примените операторские настройки после освобождения
   слотов. Дождитесь положительной проверки образа по запросу либо при
   предварительной загрузке. Закрепите `sandboxEnvironment: math@2` в новых
   версиях этапов. Проверьте digest, `podmanNetwork=none` и результат пробы
   до запуска расчёта.
4. Для отката остановите новые назначения на эту версию и выберите
   предыдущие проверенные Workflow для новых запусков. Сохраните точные
   привязки и образы для уже сохранённых запусков. Если ссылок нет,
   оператор может вернуть предыдущую политику после освобождения слотов
   и удалить только невостребованный образ. При сбое проверки не заменяйте
   его автоматически другой средой.

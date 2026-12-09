# Source checklist: точные документы на Qwen4/32768

Срез: 9 декабря 2026 года. Задача: [V537-002](../../tasks/v537-002-source-checklist-qwen32k.yml).
Это повтор [первой серии GLM/4096](source-checklist-documents-evaluation-20261209.md)
по решению пользователя: использовать текущую Qwen4 и увеличить предел ответа
до 32768 токенов. Исторический результат не переписан.

## Протокол и границы

Два прежних авторских приложения, шесть фиксированных утверждений, три повтора
и два варианта дают 12 Audit members и 72 исходных утверждения. Исходники,
checklist, OpenAPI и закрытый эталон побайтово совпадают с первой серией.
Control использует прежние source-only инструкции; candidate — существующие
document-aware инструкции и точную передачу выбранного OpenAPI. Оба варианта
используют Qwen4/32768, batch 2, максимум три попытки, concurrency 4 и конечный
wall budget 18000000 ms. Ни один неудачный результат не заменяется новым member.

| Параметр | Оба варианта |
| --- | --- |
| ModelPolicy | `source_checklist_qwen4_32k@1` |
| Модель | `lm_studio/qwen4-35b-a3b-abliterated@5b575331d2f5ddf4/audit-completion-model` |
| Context / output | 262144 / 32768 токенов |
| Model calls / tool calls | 16 / 32 |
| Total tokens / temperature | 25000000 / 0.6 |
| Control | `eval-source-checklist-control@2` → `eval-source-checklist-control-workflow@1` |
| Candidate | `source-checklist@6` → `audit-source-check@7` |

Политика закрепляет уже выбранный на demo маршрут Qwen4 и одобренный пользователем
предел ответа. Глобальные настройки моделей не менялись. Новые неизменяемые
идентичности опубликованы дополнительно; прежние байты и digest сохранены.
Runtime, Server и схема БД этой задачей не изменялись. Перезапуск существующих
процессов при пустой очереди сохранил их команды, окружение и бинарники.

Эксперимент `experiment-be84554b800d51378aa8b1186b85ad27`, Project
`project_33b94bb45fb401037d8870e1fb376916`, dataset
`source-checklist-qwen32k-v1`. Plan:
`sha256:ce99f9e21cf17aca901f64b80f63187ea99e35a3bf73a625644ef7bf5ebe8ec7`.
Все девять обязательных измерений native pins равны. Runtime-build,
model-revision и tool-docstrings native pins недоступны; не выдаём их за
проверенное равенство. Фактические версии demo отдельно сохраняются в evidence.

Сравнение оценивает эффект документов внутри Qwen4/32768. Разница с первой
серией одновременно включает смену модели и output budget; она не выделяет
эффект одной из этих переменных. Это знакомые авторские probes, а не независимый
held-out benchmark или измерение discovery recall. Agent review не заменяет
аутентифицированный `human-review@1`.

## Smoke и доставка трейсов

Отдельный ordinary Audit `audit_34e480276aa04b88bd25ee60ee78c75f` проверил
material-set с двумя утверждениями ExpenseDesk. Один Run успешно завершён,
два результата приняты одним `submit_results`; оба верны по закрытому эталону.
Политика запрещает self-approval, а код его допускает; проверка организации
перед owner/finance доступом работает. Точный выбранный документ прочитан.

До formal dispatch сверены фактический model route, digest политики и доставка
всех 7 model spans и 14 Worker tool spans, без collector gap. Smoke израсходовал
186986 токенов, оценка стоимости $0.0195152 с complete coverage. Он не входит
в 72 формальных утверждения. [Smoke evidence](../../tasks/evidence/v537-002-smoke-20261209.json).

## Статус формальной серии

Серия запущена 2026-12-09 17:44:20 UTC. Результаты ещё собираются; успешный smoke
не является доказательством улучшения качества всей серии.

## Учёт стоимости

У demo локальная Qwen использует синтетическую gateway estimate: $0.10 за миллион
input tokens и $0.30 за миллион output tokens. Эти USD показывают сопоставимую
оценку по настроенному тарифу, а не счёт провайдера. Старая GLM-серия сохраняет
свой исходный reported cost; денежные значения между моделями нельзя трактовать
как одинаковую фактическую оплату. Суммируются native Audit costs один раз,
без повторного добавления дочерних Run costs.

## Проверки и evidence

`go test -count=1 ./tests/eval/source_checklist_documents`, `make test-config`
и `make lint` прошли. Схема зависимостей пересобрана `make docs-dependencies`.
Новая задача меняет конфигурацию и её проверки; дополнительных тестовых БД не
создавалось. Прежние real-PostgreSQL/process проверки batch и isolated compaction
сохранены в [диагностике первой серии](source-checklist-documents-evaluation-20261209.md).

- [Frozen dispatch](../../tasks/evidence/v537-002-dispatch-20261209.json)
- [Проверки](../../tasks/evidence/v537-002-verification-20261209.json)
- [Smoke](../../tasks/evidence/v537-002-smoke-20261209.json)

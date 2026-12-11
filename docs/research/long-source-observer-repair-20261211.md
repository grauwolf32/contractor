# Исправление наблюдателя длинной серии

V547-005,2026-12-11. Пользователь выбрал продолжение оставшихся шести позиций
на прежней Qwen с concurrency1. Завершённая пара crAPI не повторяется;
исходный отменённый эксперимент и расходы прерванного VaultPay сохраняются.
[Выбранные позиции](long-source-cycle-budget32k-restart-20261211/continuation-proposal.json).
Новая native identity/protocol фиксируется до dispatch в V547-002.

`tests/eval/long_source_cycle/supervisor.py` восстанавливает точное множество
member → Audit → Task attempt → Run до проверки ёмкости. Учитываются только
Runs данного плана, уже присутствующие в нужном trace inventory. Другие
кампании и qualification не уменьшают оставшийся объём; ещё не доставленный
Run всё ещё требует места. Максимум8 members ×60 Tasks ×1 attempt.

`campaign.py` использует этот observer в реальном launcher. Нет generic
exception → cancel. Ошибка чтения, невалидные метаданные или неизвестный
progress сохраняют `unknown`; наблюдатель повторяет чтение в ограниченном
окне native wall budget +10min. Native token/work/wall caps остаются владельцем
лимитов. При остановке самого observer модельная работа не получает retry.
Start требует явного флага, точного закоммиченного протокола и исходного
idempotency key; running state запрещает повторный Start даже без receipt.

Только подтверждённая нехватка согласованной ёмкости, durable collector gap
или авторитетное изменение model/admission вызывают существующий native
Cancel с постоянным ключом. Неудачный fresh preflight вообще не отправляет
команду. Cancelled/current после release собирается как terminal outcome
без ожидания `finished` и без новой проверки свободного места. История
наблюдений дописывается атомарно, с лимитом8192 записей/32MiB. OS file lock
не допускает второго наблюдателя той же серии.

Проверено24 deterministic tests через настоящий локальный HTTP сервер и
весь Python пакет long_source_cycle. Регрессия:53 original Runs +12 qualification
в inventory544 требуют427 новых slots;479 свободных достаточно. Старый
порядок с требованием480 на той же фикстуре действительно падает. Проверены
cold resume, шесть новых позиций, unknown progress, исчерпание, gap, отсутствие
повторного Start/Cancel, terminal cancellation с partial usage и сохранение
предыдущей истории. Model calls в этих тестах отсутствуют.

Это исправление наблюдения и запуска исследования, не Runtime/Server release,
не изменение prompts/compaction и не новое доказательство качества профиля.

Дополнительно read-only проверено на настоящем demo: отменённый исходный
эксперимент восстанавливает все54 child Runs и сразу допускает terminal
collection; новый ready-план содержит ровно6 members,0 Runs и требует360
слотов. Model settings совпадают, admission1. Команды Start/Cancel при этой
проверке не отправлялись. Предыдущие частные full8/qualification entry points
сохранены как evidence и выведены из запуска; новая qualification не нужна.

`make lint` прошёл; Ruff прошёл. Карта пересобрана и проверена,21 browser test
passed/0skipped. Изменения находятся на рабочей ветке, не merged в main.

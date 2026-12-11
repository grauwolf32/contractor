# Продолжение шести позиций длинного сравнения

Дата:2026-12-11. Пользователь явно разрешил исправить observer и продолжить
оставшиеся6 позиций, не повторяя готовую пару. Статус на20:59MSK: **running**, старт20:57:45MSK;
первая из6 позиций control/VaultPay repeat1 выполняется, остальные5 ещё не отправлены.
[Замороженный протокол](long-source-cycle-continuation6-20261211/protocol.json).
[Исправление наблюдателя](long-source-observer-repair-20261211.md).

Native experiment: `experiment-fd0f3b810a6b64d2be38503cb4f834c7`.
В исходном Project используются прежний Dataset и те же caseSha256/bindingSha256:
VaultPay repeat1 control/candidate, VaultPay repeat2 control/candidate,
crAPI repeat2 control/candidate. Завершённая crAPI repeat1 пара остаётся в
[исходной серии](long-source-cycle-budget32k-evaluation-20261211.md).
Прерванный VaultPay control сохраняется отдельно как overhead; повторяется
только эта одна interrupted позиция, ещё5 позиций раньше не запускались.

Модель `lm_studio/qwen4-35b-a3b-abliterated`, concurrency1,60Tasks/60Runs,
те же profiles/tools/Skills/prompts, output32768, trigger32768 и отдельный
16KiB предел summary. Новый Server/Runtime build не разворачивается.

Из исходного лимита128M вычтены16 699 406 известных токенов: остаток
**111 300 594**. У прерванной позиции token coverage partial; неизвестный
расход отменённого вызова не считается нулём. Это лимит observed tokens,
а не доказанный полный расход. Из12h вычтено3 965 825ms исходного окна
выполнения, остаток39 234 175ms. Время ремонта между окнами не включено;
это сумма двух окон выполнения, не непрерывный12-часовой эксперимент.

Fresh trace inventory не сбрасывается: в нём сохранены12 qualification +54
original Runs. На6×60 возможных Runs достаточно478 свободных мест из544.
Квалификация уже пройдена на тех же closures; дополнительных smoke model
calls и повторного запуска готовой пары нет. Native human review unscored;
автоматического повышения профиля и изменений по промежуточным ответам нет.

[Запуск и live проверка observer](long-source-cycle-continuation6-20261211/execution-start.json).
Протокол закоммичен в `c28c629bdde5e99b14f6a94ff3fecb8f9dba449f` до Start.
Observer исправлен в `9108bbf4992d231c7b1cc535e7a0ff6d24927f4c`.
В рамках проверки переподключён только observer: native revision, Audit и Run
сохранены, start receipt не менялся, Cancel не отправлялся, prefix истории
сохранился. Первый исходный Run успешно завершён,11 model calls, traces
сверены; следующий child Run уже выполняется. Worker и compactor используют
тот же точный Qwen alias. Это проверка инфраструктуры, не новый quality result.

Python suite24passed/0skipped, `make lint` passed, map build/check passed,
21 browser tests passed/0skipped. Рабочая ветка не merged в main; observer
выполняется из неё. Native серия и сбор evidence продолжаются независимо
от текущего сообщения; finished/cancelled outcomes сохраняются со всеми6
members и native cost completeness.

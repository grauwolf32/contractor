# Продолжение шести позиций длинного сравнения

Дата:2026-12-11. Пользователь явно разрешил исправить observer и продолжить
оставшиеся6 позиций, не повторяя готовую пару. Статус: **finished/current**, все6 позиций completed/released к22:48MSK
11декабря; сбор96Run и полная сверка traces закончены22:48:59MSK.
[Итоговый учёт](long-source-cycle-continuation6-20261211/final-accounting.json).
Native members succeeded, но каждый Audit закончен failed generator compaction.
Сохранены27 396 378tokens с полным учётом для шестёрки; вместе с прежней
crAPI repeat1 парой —137Runs и40 177 539tokens. Все8 исходных сопоставимых
позиций представлены без потери trace inventories. Дополнительно остаются
отдельными старый cancelled VaultPay overhead13Runs/3 918 245known tokens
(partial), все qualification и исходная8192-серия с её instrumentation limits.

| Пара | Accepted checks control / narrow | Tokens control / narrow |
| --- | ---: | ---: |
| crAPI repeat1, сохранённая | 10 /16 | 5 435 762 /7 345 399 |
| VaultPay repeat1 | 14 /8 | 5 924 971 /2 939 807 |
| VaultPay repeat2 | 8 /6 | 3 383 139 /2 299 491 |
| crAPI repeat2 | 8 /16 | 4 372 098 /8 476 872 |

Итого40vs46 принятых выводов: narrow+15% при19 115 970vs21 061 569tokens
(+10,18%); tokens/check477 899vs457 860 (narrow−4,19%). После committed
compaction31vs27 принятых выводов. Это execution efficiency, source precision
остаётся unscored. Ни одного accepted check ordinal>30. Из8 последних failed
generator Runs6 summary_too_large,2 ineffective. Сопоставление по проектам
неоднородно; результаты не доказывают long-horizon robustness. Следующий
повтор после исправления24KiB/one-repair получает отдельную identity, сохраняя
эту серию неизменной. Ни одного её member дополнительно не перезапускали.

Ниже — исторический промежуточный срез21:37MSK, сохранённый как этап анализа.

[Замороженный протокол](long-source-cycle-continuation6-20261211/protocol.json).
[Исправление наблюдателя](long-source-observer-repair-20261211.md).

## Промежуточное сравнение двух завершённых пар

[Снимок21:37MSK с полным учётом](long-source-cycle-continuation6-20261211/interim-2137.json).
Все76 Runs двух пар сверены received/native. Native Audits/members completed/
succeeded, но каждый из4 Audits заканчивается failed generator из-за compaction.
Это не4 безошибочных цикла. Accepted check — принятый платформой вывод модели,
не независимо подтверждённый Finding; полная source adjudication не закончена.

| Пара | Checks control / narrow | Checks после committed compaction control / narrow | Все tokens control / narrow | Narrow tokens/check |
| --- | ---: | ---: | ---: | ---: |
| crAPI repeat1, сохранённая | 10 /16 | 8 /13 | 5 435 762 /7 345 399 | −15,54% |
| VaultPay repeat1, продолжение | 14 /8 | 11 /2 | 5 924 971 /2 939 807 | −13,17% |

По двум парам вместе:24 accepted checks в каждом варианте;11 360 733 против
10 285 206 tokens — narrow расходует на9,47% меньше. После committed compaction
получены19 против15 принятых выводов. Это две пары на разных знакомых fixtures,
без независимого graders/held-out corpus; усреднение не доказывает превосходство
качества. На crAPI narrow прошёл дальше, на VaultPay — остановился раньше.

Для сопоставимого участка VaultPay — первые8 checks, одинаковые12 Tasks —
control потратил2 737 420 tokens, narrow2 599 253: экономия5,05%. Внутри этого
участка checker tokens снизились на10,04%, generator tokens выросли на3,39%.
В generator Task10 поступало по6 предыдущих observations; их JSON занимал
14 320 bytes в control и20 727 в narrow (+44,74%). Контекст целиком24 751 против
31 162 bytes. Число observations одинаково, но содержание не идентично;
это измерение объёма передачи, не изолированное доказательство причинности.

Оба VaultPay generator остановились с `summary_too_large`: control Task22
после7 committed compactions и при14 observations/38 оставшихся Task+Run slots;
narrow Task13 после2 committed compactions и при8 observations/47 slots.
Последняя сохранённая сводка control15 294 bytes и narrow12 408 bytes — **не
размер отвергнутой сводки**. Общий предел16KiB UTF-8 по-прежнему действует
отдельно от32768 output tokens. Этот предел и накопление контекста остаются
ограничением наблюдаемого горизонта; ни одного check с ordinal>30 ещё нет.

Вывод среза: экономия tokens/check сохраняется, преимущество по числу проверок
неустойчиво; устойчивость качества после compaction и на длинном горизонте
пока не установлена. Повторные позиции продолжаются с прежними параметрами,
готовые пары не повторяются, лимиты и prompts по этим результатам не меняются.
Исходный cancelled VaultPay overhead13Runs/3 918 245 known tokens с partial
coverage сохраняется отдельно и не скрывается в метрике завершённых пар.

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

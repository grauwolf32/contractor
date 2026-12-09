# Discovery, независимая проверка и retest

`web-discovery-review@1` запускает один model-free ffuf, затем один ограниченный
HTTP review в том же обычном Run. Его одноимённый AuditProfile создаёт одну
исследовательскую задачу. Передайте точные `brief`, `engagement`, `wordlist` и
параметр `target` с `FUZZ`; optional `source` и `materials` дают дополнительный
контекст. В engagement должны быть разрешены исходный target, нужные методы и
credential identities. Текст отчёта, найденный URL и название профиля не расширяют
эти разрешения.

Этот selector ffuf не принимает `credential_id` и начинает discovery анонимно.
Разрешённая identity в engagement сама по себе не создаёт login или сессию.
Reviewer использует только действительно доступные protected credential selectors;
недостающая авторизация остаётся ограничением.

Пример тела `POST /v1/projects/{projectId}/audits` после загрузки материалов:

```json
{
  "profile": {"name": "web-discovery-review", "version": "1"},
  "inputs": {
    "brief": {"namespace": "inputs", "name": "brief", "revision": "<exact-revision>"},
    "engagement": {"namespace": "inputs", "name": "engagement", "revision": "<exact-revision>"},
    "wordlist": {"namespace": "inputs", "name": "paths", "revision": "<exact-revision>"}
  },
  "parameters": {"target": "https://owned.example/FUZZ"}
}
```

Начальный результат не содержит hypothesis verdict. Он сохраняет точный scanner
report, свежие HTTP captures, проверенные условия и ограничения. Wildcard/soft-404
может дать совпадение для каждого слова; одинаковый HTTP 200 не доказывает доступ
к защищённому объекту. Пустая выдача не означает полноту discovery. Ошибка ffuf
останавливает Run до review и остаётся обычным gap Audit. Сканирование не
повторяется для восстановления записи результата.

Для отдельного утверждения используйте существующий
[`vulnerability-chaining@1`](vulnerability-chaining.md): выбранные наблюдения и
исходные материалы порождают bounded hypotheses, затем отдельный checking Run
проверяет конкретное утверждение с его точным revision. Проверка целой цепочки
должна наблюдать все переходы и конечный эффект в одном Run. Успехи разных Runs,
старые request IDs и экспортированная сессия не склеиваются в такую проверку.
Для source-only утверждений используйте `source-checklist@7` или явно выбранный
`source-checklist-graph@1` с exact checklist и документами.

Если кандидат уже сохранён как Project Finding, используйте его native check
path: `finding-source-validation@1`, затем `finding-source-retest@1`, либо HTTP
варианты `finding-http-validation@1` / `finding-http-retest@1` при наличии нужной
target/identity authority. В source check передаются актуальная revision Finding,
его исходный receipt и точный новый архив. Например, тело обычного
`POST /v1/projects/{projectId}/runs`:

```json
{
  "workflow": "finding-source-validation@1",
  "findingCheck": {
    "findingId": "<finding-id>",
    "revision": 1,
    "receiptId": "<original-receipt-id>",
    "assertion": "<the exact bounded assertion>",
    "source": {"namespace": "sources", "name": "selected-code", "revision": "<exact-revision>"}
  }
}
```

Для source retest выберите workflow `finding-source-retest@1`, сохраните то же
утверждение, укажите новый точный `source` и добавьте `baseline` — точный ref
допустимой предыдущей проверки этого Finding или поддерживаемого исходного source
discovery. Чужой baseline, неактуальная revision или недоступный source отклоняются;
не подставляйте current/latest вместо выбранной версии. Server сам сохраняет
original proposal/evidence и доверенный контекст. Не загружайте поддельные
`context`/`finding` inputs и не связывайте эти domain-only шаблоны с AuditProfile.

`Supported` означает показанный эффект в проверенных условиях; `refuted` требует
показанной защиты или изменившегося пути; отсутствующие предпосылки дают
`inconclusive`. Source retest не устанавливает соответствие production deployment
архиву и не опровергает историческую HTTP reproduction. Новая проверка сохраняется
отдельно от исходных доказательств и не выставляет analyst verdict/severity.

Этот пакет не принимает весь sitemap release: самостоятельная reconciliation,
масштабная и lifecycle qualification остаются в существующих задачах
V410-006/007/025. Katana пока не поддерживает controlled allocation HTTP transport;
его нельзя подключать к этому Audit в обход engagement. Browser, callbacks и
parallel execution остаются явно выбранными возможностями. Детерминированные
проверки доказывают доставку и границы, качество моделей измеряется отдельно.

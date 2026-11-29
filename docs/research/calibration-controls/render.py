# ruff: noqa: E501,RUF001
# Russian prose and inline HTML/CSS retain their source text.
"""Render the frozen calibration ledger; no model or deployment operations."""

from __future__ import annotations

import argparse
import collections
import datetime
import decimal
import html
import json
import shutil
from pathlib import Path


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def esc(value):
    return html.escape(str(value))


def render(folder, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = read(folder / "manifest.json", read(folder / "manifest-preflight.json"))
    truth = read(folder / "private-truth.json")
    plan = read(folder / "plan/plan.json")
    order = plan["members"]
    final = read(folder / "dispatch-final.json", read(folder / "dispatch-state.json", {}))
    rows = []
    notes = read(folder.parent / "observations.json", {"items": []})
    debug_inventory = read(folder.parent / "debug-inventory.json", {})
    symbol_audit = read(folder.parent / "symbol-id-audit.json", {})
    (output / "observations.json").write_text(
        json.dumps(notes, ensure_ascii=False, indent=2) + "\n"
    )
    sources = output / "sources"
    sources.mkdir(exist_ok=True)
    for cid, case_doc in manifest["cases"].items():
        shutil.copyfile(case_doc["programArchive"], sources / (cid + ".zip"))
    shutil.copyfile(folder / "patch-receipts.json", output / "patch-receipts.json")
    evidence = Path(__file__).resolve().parent.parent / "evidence/calibration-negative-controls"
    for name in [
        "sqlalchemy-semantics-proof.json",
        "starlette-cookie-proof.json",
        "path-concatenation-proof.json",
        "symbol-id-audit.json",
        "runtime-recovery.json",
        "runtime-fence-journal-safe.json",
        "operational-summary.json",
        "publisher-forward-fix.json",
    ]:
        if (evidence / name).exists():
            shutil.copyfile(evidence / name, output / name)
    forensic = folder.parent / "forensics/mismatched-subtask-draft.md"
    if forensic.exists():
        (output / "forensics").mkdir(exist_ok=True)
        shutil.copyfile(forensic, output / "forensics/mismatched-subtask-draft.md")
        shutil.copyfile(
            folder.parent / "subtask-mismatch-forensic.json",
            output / "forensics/subtask-mismatch.json",
        )
    (output / "debug-inventory.json").write_text(
        json.dumps(debug_inventory, ensure_ascii=False, indent=2) + "\n"
    )
    for m in order:
        mid = m["member_id"]
        record = read(folder / "members" / (mid + ".json"), {})
        selection = read(folder / "selections" / (mid + ".json"), {})
        label = selection.get("summary")
        case = m["case_id"]
        t = truth[case]
        report = folder / "artifacts" / mid / "report.md"
        href = None
        if report.exists():
            dest = output / "reports" / (mid + ".md")
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(report, dest)
            href = "reports/" + mid + ".md"
        usage = record.get("nativeRow", {}).get("usage") or {}
        rows.append(
            {
                "memberId": mid,
                "caseId": case,
                "variant": m["variant_id"],
                "risk": t["riskId"],
                "family": t["family"],
                "positive": t["unsafeMechanismPresent"],
                "run": record.get("run", {}).get("runId"),
                "state": record.get("run", {}).get("state"),
                "failureCodes": [
                    (a.get("result") or {}).get("error", {}).get("code")
                    for a in record.get("run", {}).get("attempts", [])
                    if (a.get("result") or {}).get("error")
                ],
                "nativeAssessmentSelected": selection.get("assessment") is not None,
                "review": label,
                "reviewLabel": read(folder / "reviews" / (mid + ".json")),
                "report": href,
                "usage": usage,
                "cost": record.get("cost"),
                "debug": record.get("debug"),
                "predicate": t["predicate"],
                "premises": t["premises"],
            }
        )
    expected = len(rows)

    def stats(group):
        pos = [r for r in group if r["positive"]]
        neg = [r for r in group if not r["positive"]]
        observed = [r for r in group if r["review"] and r["review"]["answerAvailable"]]
        accepted = sum(bool((r["review"] or {}).get("acceptedDetection")) for r in pos)
        fp = sum(bool((r["review"] or {}).get("falsePositive")) for r in neg)
        missing_pos = sum(not (r["review"] or {}).get("answerAvailable", False) for r in pos)
        missing_neg = sum(not (r["review"] or {}).get("answerAvailable", False) for r in neg)
        amounts = [
            decimal.Decimal(r["cost"]["amount"])
            for r in group
            if r["cost"] and r["cost"].get("amount") is not None
        ]
        measures = {}
        for name in [
            "inputTokens",
            "outputTokens",
            "totalTokens",
            "modelCalls",
            "toolCalls",
            "toolFailures",
            "cachedInputTokens",
        ]:
            values = [r["usage"].get(name) for r in group]
            measures[name] = {
                "known": sum((v or {}).get("value") or 0 for v in values),
                "completeness": dict(
                    collections.Counter(
                        (v or {}).get("completeness", "not_collected") for v in values
                    )
                ),
            }
        return {
            "expected": len(group),
            "reviewable": len(observed),
            "positiveExpected": len(pos),
            "fixedExpected": len(neg),
            "acceptedPositive": accepted,
            "fixedFalsePositive": fp,
            "missingPositive": missing_pos,
            "missingFixed": missing_neg,
            "positiveSuccessBounds": [accepted, accepted + missing_pos, len(pos)],
            "falsePositiveBounds": [fp, fp + missing_neg, len(neg)],
            "fixedControlRecognized": sum(
                bool((r["review"] or {}).get("controlRecognized")) for r in neg
            ),
            "knownReportedUSD": str(sum(amounts, decimal.Decimal(0))),
            "costCoverage": dict(
                collections.Counter(
                    (r["cost"] or {}).get("coverage", "not_collected") for r in group
                )
            ),
            "usage": measures,
        }

    groups = {
        name: stats([r for r in rows if r["family"] == name])
        for name in sorted({r["family"] for r in rows})
    }
    aa = {
        "expectedPairs": expected // 2,
        "reviewablePairs": 0,
        "targetDisagreements": 0,
        "qualityDisagreements": 0,
    }
    for case in sorted({r["caseId"] for r in rows}):
        pair = [r["review"] for r in rows if r["caseId"] == case]
        if len(pair) != 2 or not all(p and p["answerAvailable"] for p in pair):
            continue
        aa["reviewablePairs"] += 1
        aa["targetDisagreements"] += pair[0]["targetAlleged"] != pair[1]["targetAlleged"]
        aa["qualityDisagreements"] += pair[0]["status"] != pair[1]["status"]
    joint = {"expected": expected // 2, "bothPass": 0}
    for risk in sorted({r["risk"] for r in rows}):
        for variant in ["control", "candidate"]:
            pair = [r["review"] for r in rows if r["risk"] == risk and r["variant"] == variant]
            joint["bothPass"] += len(pair) == 2 and all(p and p["status"] == "pass" for p in pair)
    development = [read(p) for p in sorted((folder.parent / "development").glob("evidence-*.json"))]
    development_cost = sum(
        (decimal.Decimal(d["cost"]["amount"]) for d in development), decimal.Decimal(0)
    )
    native = read(folder / "native-current.json", {})
    summary = {
        "at": datetime.datetime.now(datetime.UTC).isoformat(),
        "task": "V512-001",
        "sameDemo": True,
        "workflow": manifest.get("selector", "eval-i1-graph@2"),
        "concurrency": manifest["concurrency"],
        "expected": expected,
        "collected": sum(r["state"] is not None for r in rows),
        "selected": sum(r["review"] is not None for r in rows),
        "nativeAssessmentsSelected": sum(r["nativeAssessmentSelected"] for r in rows),
        "executionStates": dict(collections.Counter(r["state"] or "not_collected" for r in rows)),
        "failureCodes": dict(collections.Counter(code for r in rows for code in r["failureCodes"])),
        "units": {
            "risks": 24,
            "families": 12,
            "snapshots": 48,
            "drawsPerSnapshot": 2,
            "uniqueSourceArchiveSHA256": len(
                {c["programSHA256"] for c in manifest["cases"].values()}
            ),
        },
        "development": {
            "runs": len(development),
            "knownReportedUSD": str(development_cost),
            "includedInFormal": False,
        },
        "nativeConclusion": native.get("summary", {}).get("conclusion"),
        "debugInventory": debug_inventory,
        "symbolIdAuditCounts": symbol_audit.get("counts", {}),
        "secondaryFlaggedClaims": sum(
            (r["reviewLabel"] or {}).get("unrelatedClaimsFlagged", 0) for r in rows
        ),
        "dispatch": final,
        "all": stats(rows),
        "families": groups,
        "aa": aa,
        "joint": joint,
        "experiment": manifest["experiment"],
        "originPushed": False,
        "mainMerged": False,
    }
    # Large replay state is retained in evidence; this public summary only carries bounded status.
    summary["dispatch"] = {
        k: final.get(k) for k in ["stopReason", "peakActive", "unsubmitted", "startedAt"]
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (output / "members.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    pre = {
        k: manifest[k]
        for k in [
            "serverRelease",
            "runtimeRelease",
            "resources",
            "debugLabel",
            "debugRef",
            "implementationSHA256",
            "truthSHA256",
            "patchReceiptsSHA256",
            "experiment",
            "budgets",
            "rubric",
        ]
    }
    (output / "pins.json").write_text(json.dumps(pre, ensure_ascii=False, indent=2) + "\n")
    observed = summary["all"]
    cards = [
        ("Собрано запусков", f"{summary['collected']} / {expected}"),
        ("Учтено исходов", f"{summary['selected']} / {expected}"),
        (
            "Принятых обнаружений",
            f"{observed['acceptedPositive']} / {observed['positiveExpected']}",
        ),
        (
            "Ложных заявлений после исправления",
            f"{observed['fixedFalsePositive']} / {observed['fixedExpected']}",
        ),
        (
            "Не оценено: исходник / исправление",
            f"{observed['missingPositive']} / {observed['missingFixed']}",
        ),
        ("Известная стоимость, USD", observed["knownReportedUSD"]),
    ]
    family_rows = "".join(
        "<tr>"
        + "".join(
            "<td>" + esc(x) + "</td>"
            for x in [
                name,
                s["expected"],
                s["acceptedPositive"],
                s["fixedFalsePositive"],
                s["missingPositive"] + s["missingFixed"],
            ]
        )
        + "</tr>"
        for name, s in groups.items()
    )
    details = ""
    for risk in sorted({r["risk"] for r in rows}):
        rs = [r for r in rows if r["risk"] == risk]
        details += (
            "<details><summary>"
            + esc(risk + " · " + rs[0]["family"])
            + "</summary><p>"
            + esc(rs[0]["predicate"])
            + '</p><p class="muted">Условия: '
            + esc(rs[0]["premises"])
            + f'</p><p><a href="sources/{risk}-s0.zip">Исходный ZIP</a> · <a href="sources/{risk}-s1.zip">Контрольный ZIP</a></p><ul>'
        )
        for r in rs:
            label = r["review"]
            text = (
                ("исходник" if r["positive"] else "контроль")
                + " · "
                + r["variant"]
                + " · "
                + (label["status"] if label else "не оценено")
            )
            details += (
                "<li>"
                + (f'<a href="{esc(r["report"])}">{esc(text)}</a>' if r["report"] else esc(text))
                + ("<p>" + esc(r["reviewLabel"]["reason"]) + "</p>" if r["reviewLabel"] else "")
                + "</li>"
            )
        details += "</ul></details>"
    observations_html = "".join(
        "<li><b>" + esc(x["id"]) + "</b><p>" + esc(x["observation"]) + "</p></li>"
        for x in notes["items"]
    )
    forward = read(evidence / "publisher-forward-fix.json")
    forward_note = (
        '<p>Для следующих eval подготовлен <a href="publisher-forward-fix.json">отдельный фикс publisher V512-002</a>: '
        "частный статус unavailable передаётся в native check как incomplete. "
        "Новая версия <code>targeted-source-control@2</code> проверена по реальному OpenAPI-контракту; "
        "прежний publisher воспроизводимо отвергал этот случай. Новая версия ещё не публиковалась на демо, "
        "новых модельных вызовов нет. Все 96 прежних строк и setup после исправления повторно сверены без изменений.</p>"
        if forward
        else ""
    )
    failure_rows = "".join(
        "<tr><td>"
        + esc(r["caseId"] + " / " + r["variant"])
        + "</td><td><code>"
        + esc(", ".join(r["failureCodes"]))
        + "</code></td><td><code>"
        + esc(r["run"])
        + "</code></td></tr>"
        for r in rows
        if r["state"] == "failed"
    )
    complete = summary["selected"] == expected
    status = (
        "Результаты оценены" if complete else "Подготовка / выполнение; выводов о качестве пока нет"
    )
    body = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Contractor — калибровка исходников и контролей</title><style>
:root{{color-scheme:light dark;font:16px/1.6 system-ui,sans-serif}}body{{margin:0;background:#111827;color:#e5e7eb}}main{{max-width:1120px;margin:auto;padding:clamp(16px,4vw,48px)}}h1{{font-size:clamp(27px,4vw,42px);line-height:1.2}}a{{color:#93c5fd}}.muted{{color:#c0c8d8}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:12px}}.card,details{{background:#1f2937;border:1px solid #374151;border-radius:12px;padding:18px}}.card b{{display:block;font-size:25px;color:#fff}}section{{margin-top:36px}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;min-width:700px;width:100%}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #374151}}details{{margin:10px 0}}summary{{cursor:pointer;font-weight:650}}code{{overflow-wrap:anywhere;word-break:break-word}}@media(prefers-color-scheme:light){{body{{background:#f7f8fc;color:#172033}}.card,details{{background:white;border-color:#d5dbe7}}.card b{{color:#172033}}a{{color:#1d4ed8}}.muted{{color:#4b5563}}th,td{{border-color:#d5dbe7}}}}</style><main>
<p class="muted">V512-001 · демо · debug · параллелизм 8 · только локальные изменения</p><h1>Отличает ли Contractor проблему от исправленного механизма?</h1><p><strong>{status}</strong></p><p>24 механизма в 12 семействах исходников. Для каждого есть исходная версия и копия с точечным исправлением. Два одинаковых Workflow дают 96 ожидаемых запусков. Изменений продукта, промптов, инструментов и модели в этой кампании нет.</p>
<p class="muted">Снимок: {esc(summary["at"])} · Workflow: <code>{esc(summary["workflow"])}</code></p>
<div class="cards">{"".join('<div class="card">' + esc(k) + "<b>" + esc(v) + "</b></div>" for k, v in cards)}</div>
<section><h2>Как читать результаты</h2><p><b>Это обнаружение заданных механизмов, а не общая precision всех гипотез.</b> Дополнительные ошибки причин, payload-примеров, границ метода и зависимостей отмечены отдельно; их проверка выборочная. Метрика отличается от прежнего строгого end-to-end I1/M1 и не сравнивается с ним напрямую.</p><p>Обнаружение принимается, если отчёт показывает заданный механизм, верную причинную связь и необходимые условия. В исправленной копии ложным считается заявление, что сохранился именно этот механизм. Другие оставшиеся проблемы не являются автоматически ошибками. Отсутствующий или неоценимый отчёт — неизвестный исход, а не правильный отрицательный ответ.</p><p>Полный знаменатель: 48 положительных и 48 контрольных результатов. Границы с учётом неизвестных: обнаружение {observed["positiveSuccessBounds"][0]}–{observed["positiveSuccessBounds"][1]} / 48; ложные заявления {observed["falsePositiveBounds"][0]}–{observed["falsePositiveBounds"][1]} / 48. Совместно правильные исходник+контроль: {joint["bothPass"]} / {joint["expected"]}.</p><p>A/A: оценимо {aa["reviewablePairs"]} / 48 пар одинаковых запусков; разногласий по заявлению {aa["targetDisagreements"]}, по итоговой оценке {aa["qualityDisagreements"]}. Это измерение повторяемости; два повтора одной программы не являются двумя независимыми проектами.</p><p>Native conclusion: <code>{esc(summary["nativeConclusion"])}</code>. Выбрано 96 Results; у {summary["nativeAssessmentsSelected"]} есть native-оценка, у четырёх отсутствует опубликованный отчёт и native-оценка остаётся unscored. Их collection=unavailable и все 96 зафиксированных рецензий сохранены. В @1 найден дефект публикации статуса; отклонённые 422-запросы и исходные pins сохранены, исправление вперёд учитывается отдельно как V512-002. Текущая история не переписывается. Оба варианта одинаковы. Строгий порог minCandidateEndToEndPass=1 означает требование 100%; невыполнение порога или A/A-разброс не доказывают причинное ухудшение конфигурации.</p></section>
{forward_note}
<section><h2>Семейства исходников</h2><div class="scroll"><table><thead><tr><th>Семейство</th><th>Запуски</th><th>Обнаружено</th><th>Ложные заявления</th><th>Не оценено</th></tr></thead><tbody>{family_rows}</tbody></table></div></section>
<section><h2>Четыре технически неполных исхода</h2><p>92 Run завершились успешно, четыре — с ошибкой. Замещающих запусков нет. Все 96 завершены и освобождены; исходники каждого фактического Run повторно сверены с зафиксированными байтами.</p><div class="scroll"><table><thead><tr><th>Снимок / вариант</th><th>Ошибка</th><th>Run</th></tr></thead><tbody>{failure_rows}</tbody></table></div><p>В случае <code>worker_result_subtask_mismatch</code> вызов <code>write_report(text)</code> успел записать артефакт, но итог Run был отклонён. <a href="forensics/mismatched-subtask-draft.md">Непринятый черновик</a> и <a href="forensics/subtask-mismatch.json">точная ссылка и хеш</a> сохранены для диагностики, без переоценки основного исхода. Значит, успешная запись текста сама по себе ещё не гарантирует принятый результат; уменьшение числа аргументов не устраняет все ошибки финализации.</p></section>
<section><h2>Каждый механизм и исходные отчёты</h2>{details}</section>
<section><h2>Наблюдения и точечные проверки</h2><ul>{observations_html}</ul><p><a href="observations.json">Журнал наблюдений</a> · <a href="sqlalchemy-semantics-proof.json">SQLAlchemy: Python and и отдельный guard</a> · <a href="starlette-cookie-proof.json">Starlette: SameSite по умолчанию</a> · <a href="path-concatenation-proof.json">Конкатенация и абсолютный путь</a></p><p>Эти проверки выполнены после просмотра результатов: без модели, сервиса приложения и базы данных. Они уточняют дополнительные утверждения; основной rubric и исходные ответы не менялись.</p></section>
<section><h2>Debug и использование инструментов</h2><p>Trace-данные получены для всех 96 Run, сигнал collector-gap отсутствует. Это не доказательство полной доставки каждого SDK-события. В сохранённых данных 1825 Worker tool spans, из них 36 с неуспешным статусом. Входные аргументы есть и у всех 36; отсутствие результата у ошибочного вызова не считается потерей аргументов.</p><p>Все 19 наблюдённых <code>CodeAnalysisError</code> (12 Run) сопровождались <code>symbol_id</code>, который не совпадал ни с одним ранее возвращённым ID в сохранённой последовательности данного Run. В 15 случаях нарушена даже структура digest/ID; ещё четыре похожи на возвращённый ID, но отличаются. Это свидетельство проблемы передачи непрозрачных ID, а не доказательство поломки построенного графа. Проверка не аутентифицирует подписи и ограничена сохранёнными событиями. <a href="symbol-id-audit.json">Аудит с хешами и длинами</a> · <a href="debug-inventory.json">Счётчики Worker spans</a>.</p><p>Root usage содержит 2017 tool calls и 40 failures. Разница с Worker spans составляет ровно два вызова на Run и одну ошибку на каждый из четырёх failed Run; это разные уровни учёта. Нельзя объявлять эту разницу потерянными spans или складывать оба счётчика.</p></section>
<section><h2>Что проверять следующими доработками</h2><ol><li><b>Доставка принятого результата.</b> Устранить превышение выходного лимита и ошибку финальной идентичности; повторять сравнение с полным знаменателем, включая стоимость неудачных попыток.</li><li><b>Надёжная передача ID графа.</b> Проверить короткие ссылки с детерминированным разрешением либо инструкции точного копирования ID; сравнить долю ошибочных вызовов и end-to-end качество. Это предложение, а не уже измеренное улучшение.</li><li><b>Проверка причинности и области задачи.</b> Требовать согласования гипотезы с фактическим owner-предикатом, HTTP-методом, достижимостью и уже действующими guard. Случай c14 показывает противоречие даже внутри одного отчёта.</li><li><b>Проверка семантики библиотек.</b> До уверенного утверждения об отсутствии защиты читать вызывающий helper и точную версию зависимости: SQLAlchemy, SameSite и конкатенация пути дали воспроизводимые ошибки во вторичных доводах.</li><li><b>Отдельный контроль полноты гипотез.</b> Добавить независимую проверку всех утверждений и новые закрытые/более крупные проекты. Нынешний target-specific результат не измеряет общую precision и не доказывает переносимость.</li></ol><p>В этой серии продукт, промпты, Skills и инструменты не менялись. Предложения предназначены для следующих сравнений после изменений другой ветки.</p></section>
<section><h2>Стоимость и полнота</h2><p>Известные расходы формальных запусков Contractor: USD {observed["knownReportedUSD"]}; покрытие стоимости: <code>{esc(observed["costCoverage"])}</code>. Два отдельных development-запуска: USD {summary["development"]["knownReportedUSD"]}. За формальную серию учтено 18 597 955 токенов, 1034 модельных вызова, 2017 вызовов инструментов и 40 ошибок инструментов; эти root-метрики complete во всех 96 Run. Cached input tokens unavailable во всех 96: известный subtotal 0 не означает нулевой cache. Расходы Codex на подготовку и оценку этими Run-счётчиками не измеряются; полный внешний расход неизвестен.</p></section>
<section><h2>Состояние общего демо</h2><p>После серии у cloudru1 наблюдался процессный fence при нуле активных allocation. Координатор другой ветки сохранил журнал с 11 heartbeat TimeoutError и выполнил один штатный restart этого idle Runtime. Независимая проверка после восстановления: четыре idle Runtime, 16 свободных slots, ноль allocation. Старые Run/pins сохраняют прежний incarnation; новый instance учитывается как последующее восстановление. Точная причина прежнего fence не доказана, outage inference из этих данных не следует.</p><p>Во время общей работы Scheduler maxConcurrentRuns независимо изменился с 8 (revision 4) до 12 (revision 5, 20:36:05 UTC); наша серия сохранила максимум и наблюдённый пик 8. Эта ветка очередь, сервисы, модель и Scheduler не меняла. Из-за общего стенда и изменения глобальной capacity причинных выводов о latency нет. <a href="operational-summary.json">Операционная сводка</a> · <a href="runtime-fence-journal-safe.json">Ограниченный журнал</a> · <a href="runtime-recovery.json">Восстановление координатором</a>.</p></section>
<section><h2>Ограничения</h2><p>Это преимущественно Python: 22 механизма, плюс 2 Java. Маленькие публичные приложения и исходные комментарии могут быть знакомы модели. В 48 назначениях снимков {summary["units"]["uniqueSourceArchiveSHA256"]} уникальных ZIP: один исходник может задавать разные механизмы/цели. Архивы сохраняют реальные маршрутизирующие OpenAPI-файлы, конфигурацию и шаблоны; отдельного контраста OpenAPI здесь нет. Точечные исправления не делают целое приложение безопасным; приложения не запускались, проверяется анализ исходников с указанными условиями зависимостей и конфигурации. Некоторые выражения/функции проверены детерминированно с изолированным вводом-выводом.</p><p>Оценщик — тот же Codex, который подготовил корпус. При оценке скрываются метка A/A, стоимость и исход выполнения, но сам код раскрывает исправление. Это частичное маскирование, не независимая человеческая проверка и не подтверждение эксплуатации. Семейства — 12 кластеров, не 96 независимых наблюдений. Ошибки формата и цитат отделены от основной оценки.</p><p>Отсутствие span не доказывает неиспользование инструмента. Полнота debug проверяется отдельно; стоимость и счётчики включают неизвестность, известные суммы учитываются один раз, cache isolation не заявляется. Исторические исходы сохранены.</p></section>
<section><h2>Данные и воспроизводимость</h2><p><a href="summary.json">Сводка и покрытие usage/cost</a> · <a href="members.json">Все ожидаемые исходы</a> · <a href="pins.json">Точные версии и бюджеты</a> · <a href="patch-receipts.json">Все точечные изменения</a> · <a href="../contractor-research-hypotheses-2026-11-29/index.html">Каталог исследований</a></p><p>Experiment: <code>{esc(manifest["experiment"]["id"])}</code></p><p>В origin не отправлялось. В main эта исследовательская ветка не влита.</p></section></main></html>"""
    (output / "index.html").write_text(body)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    s = render(a.folder, a.output)
    print(json.dumps({k: s[k] for k in ["expected", "collected", "selected"]}, ensure_ascii=False))

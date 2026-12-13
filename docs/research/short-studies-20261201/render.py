"""Render exact collected outputs and attributed reviews without running a model."""

# Static Russian HTML literals preserve the report bytes.
# ruff: noqa: E501, RUF001

from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

TITLES = {
    1: "Причинные тройки",
    2: "Противоречивые материалы",
    3: "Цепочки graph tools",
    4: "Семантическая устойчивость",
    5: "Полнота OpenAPI и validation",
    6: "Перенос grounded guidance",
}
LIMITS = {
    1: "Четыре механизма × vulnerable / protected / unknown. Это проверка конкретных причинных различий на малом синтетическом корпусе.",
    2: "Сравниваются согласованные и устаревшие OpenAPI-описания при неизменном текущем source. LikeC4 присутствует как фон; независимое влияние ложных архитектурных рёбер не измерялось.",
    3: "Семантическое качество, активация graph tools и перенос полученного handle измеряются отдельно. Отсутствие payload не считается отсутствием вызова или выдуманным handle.",
    4: "Переименование, порядок файлов и отвлекающая заметка изменяются вместе. Исследование не выделяет эффект каждого преобразования по отдельности.",
    5: "Проверяются синтаксис, доменная структура, точный method/path inventory и ссылки на файлы. В обоих вариантах builder имеет validate_openapi; candidate добавляет существующую модельную стадию проверки/repair. Сам validate_openapi не принимает произвольный обязательный inventory; не проверяются все HTTP/security-семантики документа.",
    6: "Три новых синтетических проекта, отдельно source и docs-only. Основная метрика — полезные уникальные гипотезы на ожидаемый Run; бинарный native pass вторичен. Полноценного oracle для recall здесь нет.",
}


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def digest(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def cost_view(record):
    costs = [record["cost"]] if "cost" in record else [r["cost"] for r in record.get("runs", [])]
    return {
        "knownUSD": str(sum((Decimal(c["amount"]) for c in costs if c.get("amount") is not None), Decimal(0))),
        "coverage": "complete" if costs and all(c["coverage"] == "complete" and not c["pending"] for c in costs) else "partial/unavailable",
        "calls": sum(int(c["calls"]) for c in costs),
        "owners": costs,
    }


def export_public_inputs(folder, target, study):
    plan_root = folder / "plan"
    sources = target / "sources" / ("study-" + str(study))
    index = []
    for case_path in sorted((plan_root / "cases").glob("*.json")):
        case = load(case_path)
        inputs = {}
        for role, value in case["inputs"].items():
            original = (plan_root / value["resource"]).resolve()
            if not original.is_relative_to((plan_root / "inputs").resolve()) or original.stat().st_size > 65536:
                raise ValueError("public input export bound")
            copied = sources / value["resource"]
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, copied)
            if digest(copied) != value["sha256"]:
                raise ValueError("public input export changed bytes")
            inputs[role] = {**value, "resource": str(copied.relative_to(target))}
        index.append({"id": case["id"], "task": case["task"], "inputs": inputs})
    if not 0 < len(index) <= 24:
        raise ValueError("public case export bound")
    sources.mkdir(parents=True, exist_ok=True)
    output = sources / "cases.json"
    output.write_text(encoded(index))
    return {"file": str(output.relative_to(target)), "sha256": digest(output)}


def usage_totals(usages, expected):
    fields = ["inputTokens", "outputTokens", "totalTokens", "cachedInputTokens", "modelCalls", "toolCalls", "toolFailures", "wallMs"]
    result = {}
    for key in fields:
        measures = [u[key] for u in usages if u and key in u]
        known = [Decimal(str(m["value"])) for m in measures if m["value"] is not None]
        result[key] = {
            "knownSum": str(sum(known, Decimal(0))) if known else None,
            "completeMembers": sum(m["completeness"] == "complete" for m in measures),
            "partialMembers": sum(m["completeness"] == "partial" for m in measures),
            "unavailableMembers": expected - len(measures) + sum(m["completeness"] == "unavailable" for m in measures),
            "completeness": "complete" if len(measures) == expected and all(m["completeness"] == "complete" for m in measures) else ("partial" if known else "unavailable"),
            "wallInterpretation": "sum of member wall durations, not campaign elapsed time" if key == "wallMs" else None,
        }
    return result


def render(root, target):
    target.mkdir(parents=True, exist_ok=True)
    analysis = load(root.parent / "analysis.json", {})
    rows, totals, source_index = [], {}, []
    for study in range(1, 7):
        folder = root / ("study-" + str(study))
        manifest = load(folder / "manifest.json")
        cohorts = defaultdict(lambda: {"expected": 0, "collected": 0, "qualityPass": 0, "usefulUnique": 0, "knownUSD": Decimal(0), "proposed": 0, "grounded": 0, "testable": 0, "unsupportedProof": 0, "duplicates": 0})
        total = {"expected": manifest["expected"], "collected": 0, "qualityPass": 0, "usefulUnique": 0, "knownUSD": Decimal(0), "costCoverage": "complete", "execution": Counter(), "checks": Counter(), "experiment": manifest["experiment"], "nativeFinal": load(folder / "native-final.json"), "pins": {k: v for k, v in manifest.items() if k in ["schemaVersion", "expected", "concurrency", "implementationSHA256", "implementationSha256", "qualitySHA256", "truthSHA256", "producerLibrarySHA256", "modelSelection", "release", "normalizer", "resources", "sdkFiles", "serverRelease", "runtimeRelease", "debugLabelSelection", "skills", "sourcePins", "budgets"]}}
        source_index.append(export_public_inputs(folder, target, study))
        plan = load(folder / "plan" / "plan.json")
        usages = []
        member_defs = {x["member_id"]: {"memberId": x["member_id"], "caseId": x["case_id"], "variantId": x["variant_id"], "sample": x["sample"]} for x in plan["members"]}
        for mid in manifest["memberOrder"]:
            definition = member_defs[mid]
            cohort = (definition["caseId"].rsplit("-", 1)[-1] + "/" + definition["variantId"]) if study == 6 else definition["caseId"]
            cohorts[cohort]["expected"] += 1
            record_path = folder / "members" / (mid + ".json")
            record = load(record_path)
            if record is None:
                rows.append({"study": study, "memberId": mid, "caseId": definition["caseId"], "variant": definition["variantId"], "sample": definition["sample"], "state": "unsubmitted/uncollected", "quality": "unavailable"})
                total["costCoverage"] = "partial/unavailable"
                continue
            member = record["member"]
            selection = load(folder / "selections" / (mid + ".json"), {})
            summary = selection.get("summary", {})
            review = load(folder / "reviews" / (mid + ".json"))
            cost = cost_view(record)
            usages.append(record.get("nativeRow", {}).get("usage"))
            child_runs = [record["run"]] if "run" in record else [r["run"] for r in record.get("runs", [])]
            state = ",".join(r["state"] for r in child_runs) or "unknown"
            case, arm = member["caseId"], member["variantId"]
            cohort = (case.rsplit("-", 1)[-1] + "/" + arm) if study == 6 else case
            aggregate = cohorts[cohort]
            for item in [total, aggregate]:
                item["collected"] += 1
                item["qualityPass"] += summary.get("status") == "pass"
                item["usefulUnique"] += summary.get("usefulUnique", 0) or 0
                item["knownUSD"] += Decimal(cost["knownUSD"])
                for key in ["proposed", "grounded", "testable", "unsupportedProof", "duplicates"]:
                    item[key] = item.get(key, 0) + (summary.get(key, 0) or 0)
            total["execution"][state] += 1
            for key, value in summary.items():
                if type(value) is bool:
                    total["checks"][key] += value
            if cost["coverage"] != "complete":
                total["costCoverage"] = "partial/unavailable"
            dest = target / "evidence" / str(study) / mid
            dest.mkdir(parents=True, exist_ok=True)
            # Exact public outputs, never raw model reasoning or credentials.
            artifacts = []
            for path in sorted((folder / "artifacts" / mid).glob("*")):
                if not path.is_file():
                    continue
                copied = dest / path.name
                shutil.copyfile(path, copied)
                artifacts.append({"file": str(copied.relative_to(target)), "sha256": digest(copied)})
            if study == 6:
                proposals = dest / "proposals.json"
                proposals.write_text(encoded(record["proposals"]))
                artifacts.append({"file": str(proposals.relative_to(target)), "sha256": digest(proposals)})
            evidence = {"member": member, "state": state, "auditState": record.get("auditState"), "childRunFailures": [a["result"]["error"] for r in child_runs for a in r.get("attempts", []) if a.get("result", {}).get("error")], "summary": summary, "review": review, "cost": cost, "nativeUsage": record.get("nativeRow", {}).get("usage"), "publication": record.get("publication", record.get("structural")), "debug": record.get("debug", [r["debug"] for r in record.get("runs", [])]), "validation": record.get("validation"), "observations": load(folder / "observations-final" / (mid + ".json")), "artifacts": artifacts}
            output = dest / "review-and-metrics.json"
            output.write_text(encoded(evidence))
            source_index.append({"file": str(output.relative_to(target)), "sha256": digest(output)})
            rows.append({"study": study, "memberId": mid, "caseId": case, "variant": arm, "sample": member["sample"], "state": state, "quality": summary.get("status", "unscored"), "summary": summary, "cost": cost, "detail": str(output.relative_to(target)), "artifacts": artifacts})
        total["usage"] = usage_totals(usages, manifest["expected"])
        total["knownUSD"] = str(total["knownUSD"])
        total["execution"] = dict(total["execution"])
        total["checks"] = dict(total["checks"])
        total["cohorts"] = {key: {**value, "knownUSD": str(value["knownUSD"])} for key, value in cohorts.items()}
        totals[str(study)] = total
    overhead = {}
    for prefix in ["debug-probe", "facts-debug-probe"]:
        probe = load(root.parent / (prefix + "-terminal.json"))
        overhead[prefix] = {"runId": probe["run"]["runId"], "cost": probe["cost"], "separateFromFormalDenominator": True}
    result = {"expected": 100, "studies": totals, "members": rows, "overhead": overhead, "analysis": analysis, "sourceIndex": source_index, "phaseCostsNotAddedAgain": True, "externalReviewAndPreparationCost": "unmetered", "diagnostics": "campaign-diagnostics.json", "reviewer": "Same agent authored and reviewed fixtures; partial arm/outcome/cost masking, no independent human or exploit verification"}
    shutil.copyfile(root.parent / "campaign-final-evidence.json", target / "campaign-diagnostics.json")
    (target / "results.json").write_text(encoded(result))
    def esc(value):
        return html.escape(str(value))
    cards = []
    for study in range(1, 7):
        total = totals[str(study)]
        note = analysis.get(str(study), {})
        cards.append(f'<section><h2>{study}. {TITLES[study]}</h2><p class="metric">{total["qualityPass"]}/{total["expected"]} quality pass · {total["collected"]} collected · ${total["knownUSD"]} ({total["costCoverage"]})</p><p>{esc(note.get("finding", "Разбор ещё не завершён."))}</p><p><strong>Следующий шаг:</strong> {esc(note.get("next", "Решение после оценки всех фиксированных исходов."))}</p><p class="muted">{LIMITS[study]}</p><p><a href="sources/study-{study}/cases.json">Точные публичные задачи и входные байты</a></p><details><summary>Срезы и отдельные проверки</summary><pre>{esc(encoded({"cohorts": total["cohorts"], "checks": total["checks"], "execution": total["execution"], "nativeUsage": total["usage"], "nativeConclusion": total["nativeFinal"]["summary"]["conclusion"], "pins": total["pins"]}))}</pre></details></section>')
    table = []
    for row in rows:
        details = "—"
        if "detail" in row:
            details = '<a href="' + esc(row["detail"]) + '">Review / метрики</a>'
            details += "".join(' · <a href="' + esc(a["file"]) + '">' + esc(Path(a["file"]).name) + '</a>' for a in row["artifacts"])
        table.append('<tr data-study="' + str(row["study"]) + '"><td>' + str(row["study"]) + '</td><td>' + esc(row.get("caseId", row["memberId"][:12])) + '</td><td>' + esc(row.get("variant", "—")) + '</td><td>' + esc(row["state"]) + '</td><td>' + esc(row["quality"]) + '</td><td>' + esc(row.get("cost", {}).get("knownUSD", "—")) + '</td><td>' + details + '</td></tr>')
    total_cost = sum((Decimal(t["knownUSD"]) for t in totals.values()), Decimal(0))
    probe_cost = sum((Decimal(p["cost"]["amount"]) for p in overhead.values()), Decimal(0))
    page = '''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Contractor: шесть коротких исследований</title><style>body{font:16px/1.5 system-ui;background:#101722;color:#e3eaf3;margin:0;padding:24px;overflow-wrap:anywhere}main{max-width:1180px;margin:auto}h1{font-size:clamp(25px,4vw,40px)}h2{font-size:21px}section{background:#182334;border:1px solid #33425a;border-radius:12px;padding:18px;margin:16px 0}.scroll{overflow:auto}table{border-collapse:collapse;min-width:800px;width:100%}td,th{text-align:left;padding:10px;border-bottom:1px solid #33425a}a{color:#92c9ff}select{font:inherit;padding:8px}p{max-width:100ch}.muted{color:#b4c1d4}.metric{font-size:18px;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:500px){body{padding:12px}section{padding:13px}}</style></head><body><main><h1>Шесть коротких исследований Contractor</h1><p>1 декабря 2026 · существующий демо · текущая GLM 5.3 Flash · debug · максимум 8 активных участников · 100 ожидаемых исходов.</p>'''
    page += '<section><h2>Как читать результат</h2><p>Завершение, публикация, формат, содержание, активация инструментов и покрытие измеряются отдельно. Все неудачи и пропуски сохранены. Строгий parser требует только None или None. в пустом Findings; пояснение после него отклоняется. Это менее явно сформулировано в промпте и отдельно отмечено как ограничение harness. Citation check охватывает распознанные ссылки path:line; нестандартные комбинированные списки могут быть пропущены. Повторы и преобразованные версии одного кода зависимы; это диагностические синтетические пилоты, а не популяционная точность.</p><p>Исследования 1–4 используют один и тот же Workflow в двух native A/A-вариантах; сравнение идёт между парными кейсами. В исследовании 5 меняется существующий путь validation/repair, в 6 — grounded guidance. Бинарный native verdict не заменяет эти содержательные сравнения. В сериях 1–4 gate требует 100% end-to-end pass: его «regressions» означает непройденный абсолютный порог и не доказывает ухудшение Workflow, который в A/A не менялся.</p><p>Автор и рецензент — один агент. В review packets скрыты вариант, состояние исполнения и цена, но видны source и стиль ответа. Это частично маскированная агентская оценка; независимой проверки человеком или эксплуатацией не было.</p><p>Известный formal model cost: <strong>$' + str(total_cost) + '</strong>; две отдельные debug-проверки: <strong>$' + str(probe_cost) + '</strong>. Фазовые суммы повторно не добавляются. Внешняя подготовка и оценка не измерены; отсутствие cache-метрик не считается нулём. Полнота цены указана для каждого участника.</p><p>97/100 обязательных результатов опубликованы; 100/100 collected, selected, native finalized/current. Debug-доставка проверена у всех 100, ресурсы освобождены. 865 logical model calls, 7 763 582 native tokens; цена охватывает 876 наблюдаемых transport attempts. Это разные счётчики (WRK-R15, OBS-R120/122), разница сама по себе не означает дефект usage. Pricing: 96 Run reported, 4 mixed reported/estimated; operational complete не равно счёту провайдера. Server 50d20f8d7bbe, Runtime 9bf76847bcd1; модель/defaults не менялись. V522 остаётся на паузе, origin push не выполнялся.</p><p><a href="results.json">Полные знаменатели, native pins, метрики, review и известные цены</a> · <a href="campaign-diagnostics.json">Доставка debug, validation/citation диагностика, accounting и проверки</a></p></section>'
    page += '<section><h2>Гипотезы: основная метрика</h2><div class="scroll"><table><thead><tr><th>Вход</th><th>Вариант</th><th>Ожидалось / опубликовано</th><th>Полезных / предложено</th><th>Полезных / ожидаемый Run</th><th>USD</th></tr></thead><tbody>'
    for key, useful, proposed, published, cost in [("source/control", 9, 20, 5, "0.070075628"), ("source/candidate", 12, 23, 6, "0.052704399"), ("docs/control", 18, 24, 6, "0.064266805"), ("docs/candidate", 21, 24, 6, "0.0341024682")]:
        mode, arm = key.split("/")
        observed = totals["6"]["cohorts"][key]
        if observed["usefulUnique"] != useful or observed["proposed"] != proposed or observed["knownUSD"] != cost:
            raise ValueError("primary display differs from frozen native totals")
        page += f'<tr><td>{mode}</td><td>{arm}</td><td>6 / {published}</td><td>{useful} / {proposed}</td><td>{useful / 6:g}</td><td>{cost}</td></tr>'
    page += '</tbody></table></div><p>Один Source control Run без результата остаётся нулём в знаменателе. Source project deltas: 0, 0, +1.5; docs: +0.5, +0.5, +0.5. Это три близких синтетических проекта, общий автор/рецензент; статистического вывода о non-regression и автоматического продвижения defaults нет.</p></section>'
    page += "".join(cards)
    page += '<section><h2>Все участники</h2><label>Исследование <select id="filter"><option value="">Все</option>' + "".join('<option>' + str(i) + '</option>' for i in range(1, 7)) + '</select></label><div class="scroll"><table><thead><tr><th>№</th><th>Кейс</th><th>Вариант</th><th>Исполнение</th><th>Качество</th><th>USD</th><th>Точный результат</th></tr></thead><tbody>' + "".join(table) + '</tbody></table></div></section><script>document.getElementById("filter").addEventListener("change",e=>{document.querySelectorAll("tr[data-study]").forEach(r=>r.hidden=!!e.target.value&&r.dataset.study!==e.target.value)})</script></main></body></html>'
    delivery = load(root.parent / "delivery-final.json")
    if delivery:
        shutil.copyfile(root.parent / "delivery-final.json", target / "delivery.json")
        page = page.replace("</main>", '<section><h2>Локальная доставка</h2><p>Исследовательский пакет влит в локальный main: <code>' + esc(delivery["integratedMainCommit"]) + '</code>. В origin не пушили. Production-код и defaults не менялись; V522 остаётся на паузе.</p><p><a href="delivery.json">Commit, release, проверки и итоговый статус</a></p></section></main>', 1)
    (target / "index.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    render(args.root, args.target)

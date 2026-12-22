"""Readable views of the selected policy and its two disjoint evaluations."""

import csv

from panels import ENV
from selection import CONTROLS, FIELDS, PRIMARY, ROUTES, budget, passed, quality


def tag(p):
    if p in CONTROLS:
        return ("Simple", "Base", "AG", "Flow")[CONTROLS.index(p)]
    return "-".join(map(str, p))


def percent(v):
    return "—" if v is None else f"{100 * float(v):.2f}%"


def leaderboard(path, policies, totals, frozen):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "rank",
                "label",
                *FIELDS,
                "route_name",
                "cost",
                "passed",
                "worst_recall",
                "worst_precision",
                *[
                    f"{e}_{k}"
                    for e in ENV
                    for k in ("correct", "wrong", "silent", "worlds_passed")
                ],
            ]
        )
        for rank, i in enumerate(frozen["order"], 1):
            p, rows = policies[i], totals[i]
            metrics = [quality(row, frozen["worlds"]) for row in rows[: len(PRIMARY)]]
            r = min(k[0] for k in metrics)
            q = (
                min(k[1] for k in metrics)
                if all(k[1] is not None for k in metrics)
                else None
            )
            writer.writerow(
                [
                    rank,
                    tag(p),
                    *p,
                    ROUTES[p[2]],
                    budget(p),
                    rank <= frozen["qualifying"],
                    float(r),
                    float(q) if q is not None else "",
                    *[n for row in rows for n in row],
                ]
            )


def summary(path, frozen, result, fixed):
    records = result["records"]
    index = result["candidate_index"]
    candidate = fixed[index]
    policy = records[index]["policy"]
    worlds = len(result["projects"]) * 4
    n_passed = sum(records[index]["metrics"][e]["passed"] for e in PRIMARY)
    planning = "взвешенный" if policy["replan"] else "обычный"
    vote = "взвешенное" if policy["robust"] else "обычное"
    lines = [
        "# Сравнение циклов X39",
        "",
        (
            f"Для переноса выбран **{tag(candidate)}**. Оба порога на этапе подбора "
            f"преодолели {frozen['qualifying']} из {len(frozen['order'])} вариантов. "
            f"Число независимых проектов для подбора и переноса — {frozen['worlds'] // 4} "
            f"и {worlds // 4} соответственно."
        ),
        "",
        (
            f"На переносе условия recall > 80% и precision > 93% выполнены "
            f"в {n_passed} из {len(PRIMARY)} основных сред. Метрики рассчитаны по всем проектам вместе. "
            "Blind и Known показаны отдельно для диагностики. "
            "Один мир содержит 96 разрешимых целей и 32 цели для отказа. "
            "Четыре мира одного проекта связаны."
        ),
        "",
        (
            f"Маршрут {policy['route_name']}, глубина {policy['depth'] or '10–11'}, "
            f"предел отрыва {policy['margin']}, {planning} выбор вопросов, "
            f"{vote} голосование, "
            f"модель риска {'X39' if policy['joint'] else 'X36'}, "
            f"порог {policy['cut']}%, расход {policy['cost']} условных токенов на мир."
        ),
        "",
    ]
    if frozen["status"] == "exploratory":
        lines += [
            "На подборе никто не прошёл цель. Этот кандидат только для дальнейшего изучения.",
            "",
        ]
    lines += [
        "## Перенос выбранного цикла",
        "",
        "| Среда | Верно | Ошибок | Отказов | Recall | Precision | Успешные миры |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for env in ENV:
        m = records[index]["metrics"][env]
        lines.append(
            f"| {env} | {m['correct']} | {m['wrong']} | {m['silent']} | "
            f"{percent(m['recall'])} | {percent(m['precision'])} | "
            f"{m['passing_worlds']}/{worlds} |"
        )
    lines += [
        "",
        "## Контроль в H80",
        "",
        "| Цикл | Верно | Ошибок | Отказов | Recall | Precision | Расход на мир |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p, item in zip(fixed, records, strict=True):
        m = item["metrics"]["H80"]
        lines.append(
            f"| {tag(p)} | {m['correct']} | {m['wrong']} | {m['silent']} | "
            f"{percent(m['recall'])} | {percent(m['precision'])} | {budget(p)} |"
        )
    lines += [
        "",
        "## Семейства на переносе в H80",
        "",
        "| Семейство | Проектов | Recall | Precision | Оба порога |",
        "|---|---:|---:|---:|---|",
    ]
    for family in sorted({p["family"] for p in result["projects"]}):
        rows = [
            p["counts"][index][5::8]
            for p in result["projects"]
            if p["family"] == family
        ]
        t, w, u = (sum(r[k] for batch in rows for r in batch) for k in range(3))
        count = 4 * len(rows)
        r, q = quality([t, w, u, 0], count)
        lines.append(
            f"| {family} | {len(rows)} | {percent(r)} | {percent(q)} | "
            f"{'да' if passed(t, w, count) else 'нет'} |"
        )
    lines += [
        "",
        (
            "Поиск ограничен заданной сеткой, генератором проектов и двумя фиксированными "
            "моделями риска. Результат не доказывает оптимальность на новых задачах или реальных LLM."
        ),
        "",
        (
            "[Рейтинг на подборе](ranking.csv) · [План](plan.json) · "
            "[Зафиксированный выбор](selection.json) · [Перенос](transfer.json)"
        ),
        "",
    ]
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))

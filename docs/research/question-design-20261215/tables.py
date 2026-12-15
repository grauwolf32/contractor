"""Generate the family table and a compact per-device ledger from a scored panel."""

import json
from statistics import mean

from choices import ARMS
from score import ROOT

NAMES = {
    "FC": "Фиксированное / код",
    "FL": "Фиксированное / GLM",
    "GC": "GLM / код",
    "GL": "GLM / GLM",
}
LABEL = {
    "abstain": "отказ",
    "delivery": "сбой",
    "reserve": "резерв",
    "generation": "меню",
    "selection": "выбор",
    "wrong": "ошибка",
    "right": "верно",
    "over-budget": "лимит",
    "no-split": "нет пары",
}


def dec(y):
    return "—" if y is None else f"{y:.2f}".replace(".", ",")


def num(n):
    return f"{n:,}".replace(",", " ")


def render(root):
    results = json.loads((root / "results.json").read_bytes())
    raw = json.loads((root / "evidence.json").read_bytes())
    report = results["summary"]
    rows = results["paths"]
    log = {x["key"]: x for x in raw["runs"]}
    title = "G40" if root == ROOT else "G40B"
    out = [
        f"# {title} · Разбор по задачам",
        "[Отчёт](README.md) · [Решения](results.json) · [Квитанции и ответы](evidence.json)",
        "Первый символ задаёт меню, F для фиксированного и G для предложенного GLM. Второй задаёт выбор, C для кода и L для GLM. Во всех четырёх случаях итоговый вывод делает живой Reviewer. Совпадающие снимки внутри одной серии и задачи используют одну публикацию.",
        "## Закрытый список",
    ]

    def table(headers, lines):
        out.append(
            "\n".join(
                [
                    "| " + " | ".join(headers) + " |",
                    "|---|" + "---:|" * (len(headers) - 1),
                ]
                + ["| " + " | ".join(map(str, line)) + " |" for line in lines]
            )
        )

    def summary(d):
        return [
            [
                a,
                NAMES[a],
                d[a]["right"],
                d[a]["wrong"],
                d[a]["abstain"],
                d[a]["skip"],
                dec(d[a]["recall"]),
                dec(d[a]["precision"]),
                num(d[a]["tokens"]),
                num(round(d[a]["tokens"] / d[a]["n"])),
            ]
            for a in ARMS
        ]

    headers = [
        "Путь",
        "Меню / выбор",
        "Верно",
        "Ошибки",
        "Отказы",
        "Пропуски",
        "Recall, %",
        "Precision, %",
        "Токены",
        "На путь",
    ]
    s = report["panels"]["closed"]
    table(headers, summary(s))
    out.append("## Качество одного измерения")
    out.append(
        "Однозначность учитывает все четыре возможные истины на устройство. Пары учитывают шесть пар прогнозов. Для пропуска до выбора обе величины нулевые. Сбой публикации после выбора сохраняет оценку вопроса. Последние два столбца относятся к единственному реально назначенному правилу устройства."
    )
    table(
        [
            "Путь",
            "Запросы",
            "Однозначно / 96",
            "Пары / 144",
            "Лучший вопрос / 24",
            "Истина различима",
            "Из них принято",
        ],
        [
            [a]
            + [
                s[a][k]
                for k in [
                    "measurements",
                    "singled",
                    "pairs",
                    "best",
                    "identifiable",
                    "confirmed",
                ]
            ]
            for a in ARMS
        ],
    )
    out.append("## Эффект замены одного компонента")
    out.append(
        "Разности в процентных пунктах. Указано исключаемое семейство. Первая строка использует весь набор. Взаимодействие показывает, насколько изменилась польза выбора GLM при переходе от фиксированного меню к сгенерированному."
    )
    table(
        [
            "Без семейства",
            "Генерация · вопрос",
            "Выбор · вопрос",
            "Взаимодействие · вопрос",
            "Генерация · recall",
            "Выбор · recall",
            "Взаимодействие · recall",
        ],
        [
            [label if label != "all" else "Все включены"]
            + [
                dec(value[k][f])
                for k in ("rate", "recall")
                for f in ("gen", "pick", "interaction")
            ]
            for label, value in sorted(
                report["effects"].items(), key=lambda z: z[0] != "all"
            )
        ],
    )
    table(
        ["Переход", "Вопрос лучше", "Вопрос хуже", "Верный получен", "Верный потерян"],
        [
            [p.replace("-", " → ")]
            + [v[k] for k in ("better", "worse", "gains", "losses")]
            for p, v in report["pairs"].items()
        ],
    )
    out.append("## Набор вопросов")
    detail = []
    for basis in "FG":
        eligible = [m for m in results["menus"] if m["source"] == basis and m["valid"]]
        for field, label in (
            ("uniform", "Случайный"),
            ("randomSplit", "Случайный разделяющий"),
            ("top", "Лучший в меню"),
            ("grid", "Лучший в области"),
        ):
            vals = [
                m[field] if field in ("uniform", "randomSplit") else m[field][0]
                for m in eligible
            ]
            detail.append(
                [basis, label, len(vals), dec(25 * mean(vals)) if vals else "—"]
            )
    out.append(
        "Здесь учитываются только доступные меню. Случайный контроль использует точное среднее. Полный перебор по 214 допустимым входам даёт потолок в этом классе функций."
    )
    table(["Меню", "Правило", "Устройств", "Однозначность, %"], detail)
    out.append("## Каждое устройство")
    out.append(
        "В ячейках сначала номер вопроса в своём меню, затем число однозначных версий из четырёх и итог. Прочерк в начале означает, что измерение не состоялось. Причины пропусков приведены в отчёте."
    )

    def cell(x):
        return (
            ("—" if x["index"] is None else str(x["index"] + 1))
            + " · "
            + str(x["singles"])
            + " · "
            + LABEL[x["status"]]
        )

    registry = []
    for i in sorted({p["case"] for p in rows}):
        matched = {
            p["arm"]: p for p in rows if p["case"] == i and p["condition"] == "closed"
        }
        registry.append([i, matched["FC"]["family"]] + [cell(matched[a]) for a in ARMS])
    table(["ID", "Семейство", *ARMS], registry)
    out.append("## Открытый список")
    out.append(
        "Три устройства, на каждом два сценария. В одном истинное правило доступно, в другом требуется отказ. Пропущенный запуск не считается отказом. Нулевая доля публикаций оставляет precision неопределённой."
    )
    table(headers, summary(report["panels"]["stress"]))
    out.append("## Доставка")
    out.append(
        "Физические вызовы считаются один раз. В стоимости каждого логического пути учтены все его стадии, поэтому складывать по столбцам двух таблиц нельзя."
    )
    table(
        ["Часть", "Run", "Успешно", "Выше резерва этапа", "Вызовы", "Токены", "USD"],
        [
            [
                label,
                d["n"],
                d["states"].get("succeeded", 0),
                d["aboveGrant"],
                d["calls"],
                num(d["tokens"]),
                d["dollars"],
            ]
            for label, d in report["execution"].items()
        ],
    )
    for k, item in sorted(log.items()):
        if item["native"] != "succeeded":
            out.append(
                f"- {k} · `{item['run']}` · `{item.get('failure', item['native'])}` · {num(item['tokens'])} токенов"
            )
    return "\n\n".join(out) + "\n"

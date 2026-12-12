"""Rebuild or verify the archived numerical report. No model or service is required."""

import argparse
import json
import sys
from decimal import Decimal

from combine_metrics import CAPS
from metrics_resume import DATA, load_snapshot
from synthesis_metrics import assemble, review_cost


def number(value):
    return f"{value:,}".replace(",", " ")


def duration(micros):
    seconds = (micros + 500_000) // 1_000_000
    return f"{seconds // 60}∶{seconds % 60:02d}"


def ratio(m):
    return f"{m['useful']}/{m['checks']}"


def table(title, header, rows):
    lines = ["## " + title, "", header, "|" + "---|" * (header.count("|") - 1)]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def report(result):
    profiles = result["profiles"]
    members = result["members"]
    details = result["timing"]
    cost = result["review"]
    sections = [
        "# Результаты серии 12 декабря 2026 года",
        (
            "[Методика, ограничения и воспроизведение](README.md) · "
            "[Журнал](runs.csv) · [Снимок](snapshot.json)"
        ),
        (
            "Эти таблицы создаёт `publish_metrics.py`. Дробь в столбцах проверок показывает "
            "число полезных по оценке GLM среди принятых. Время дано в минутах и секундах."
        ),
    ]
    totals = {
        k: sum(p[k] for p in profiles)
        for k in (
            "runs",
            "tokens",
            "checks",
            "useful",
            "checkpoints",
            "lastCompactFailures",
        )
    }
    sections.append(
        f"Всего {totals['runs']} Run, {number(totals['tokens'])} токенов, "
        f"{totals['checkpoints']} сжатий и {ratio(totals)} проверок. "
        f"С ошибкой сжатия завершились {totals['lastCompactFailures']} финальных генераторов."
    )
    sections.append(
        table(
            "Полный цикл по двум проектам",
            "| Профиль | Run | Время | Все токены | Проверки | Полезных на 1 млн | Ошибок в конце |",
            (
                [
                    p["profile"],
                    p["runs"],
                    duration(
                        sum(
                            details[m["id"]]["duration_us"]
                            for m in members
                            if m["profile"] == p["profile"]
                        )
                    ),
                    number(p["tokens"]),
                    ratio(p),
                    f"{p['useful'] * 1e6 / p['tokens']:.2f}",
                    f"{p['lastCompactFailures']}/2",
                ]
                for p in profiles
            ),
        )
    )
    sections.append(
        table(
            "Все восемь позиций",
            "| Код | Проект | Профиль | Run | Время | Токены | Проверки | После сжатия | Группы¹ |",
            (
                [
                    m["id"],
                    m["case"],
                    m["profile"],
                    m["runs"],
                    duration(details[m["id"]]["duration_us"]),
                    number(m["tokens"]),
                    ratio(m),
                    f"{m['postUseful']}/{m['postChecks']}",
                    m["semanticFamiliesAmongUseful"]
                    if m["semanticFamiliesAmongUseful"] is not None
                    else "н/д",
                ]
                for m in members
            ),
        )
    )
    sections.append(
        "¹ Число смысловых групп среди полезных проверок внутри позиции. "
        "Для VaultPay смысловая группировка отсутствует. Группы могут повторяться между позициями."
    )
    cuts = []
    for p in profiles:
        pair = sorted(
            (m for m in members if m["profile"] == p["profile"]),
            key=lambda m: m["case"],
        )
        for cap in CAPS:
            parts = [m["prefixes"][str(cap)] for m in pair]
            total = {
                k: sum(r[k] for r in parts) for k in ("useful", "checks", "tokens")
            }
            cuts.append(
                [
                    p["profile"],
                    cap // 1_000_000,
                    ratio(parts[0]),
                    ratio(parts[1]),
                    ratio(total),
                    number(total["tokens"]),
                ]
            )
    sections.append(
        table(
            "Бюджет на каждый проект",
            "| Профиль | Порог, млн | crAPI | VaultPay | Вместе | Учтено токенов |",
            cuts,
        )
    )
    sections.append(
        "Порог применяется к каждому проекту отдельно. "
        "Если следующий Run пересёк границу, учитывается только предыдущая часть последовательности."
    )
    sections.append(
        table(
            "Сжатие и чтение общего документа",
            "| Профиль | Токены сжатия | Сжатия | Генераторы | Чтения | После сжатия | Повторы | "
            "Генераторы с повтором / со сжатием |",
            (
                [
                    p["profile"],
                    number(p["cpTokens"]),
                    p["checkpoints"],
                    p["generatorRuns"],
                    p["aggregateReads"],
                    p["readsAfterCheckpoint"],
                    p["repeatReadsAfterCheckpoint"],
                    f"{p['runsWithRepeatAfterCheckpoint']}/{p['generatorRunsWithCheckpoint']}",
                ]
                for p in profiles
            ),
        )
    )
    sections.append(
        table(
            "Последняя пара размеров запроса в финальном генераторе",
            "| Код | До, токены | После, токены | Сводка, байт | Итог Run |",
            (
                [
                    m["id"],
                    number(m["terminal"]["lastPromptBefore"]),
                    number(m["terminal"]["lastPromptAfter"]),
                    number(m["terminal"]["lastSummaryBytes"]),
                    "Ошибка сжатия"
                    if m["terminal"]["compaction_failure"]
                    else "Завершён",
                ]
                for m in members
            ),
        )
    )
    sections.extend(
        [
            "## Отдельная стоимость ревью GLM",
            (
                f"Шлюз сообщил расход для {cost['metered']} из {cost['requests']} запросов продолжения. "
                f"На них ушло {number(cost['tokens'])} токена и {cost['known_usd']} USD. "
                f"Оценка продолжения с резервом равна {cost['estimate_usd']} USD. "
                f"Общая оценка с начала учёта составила "
                f"{Decimal(cost['combined_estimate_usd']):.2f} USD при лимите {cost['limit_usd']} USD. "
                "Полная сумма списания неизвестна."
            ),
        ]
    )
    return "\n\n".join(sections) + "\n"


def reproduce(folder=DATA):
    snapshot, ledger = load_snapshot(folder)
    return {
        **assemble(snapshot, ledger),
        "native": snapshot["native"],
        "timing": {
            key: {"duration_us": m["duration_us"], "finalization": m["finalization"]}
            for key, m in snapshot["members"].items()
        },
        "review": review_cost(snapshot["review"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="compare with the committed report"
    )
    mode.add_argument(
        "--json", action="store_true", help="print calculated metrics as JSON"
    )
    mode.add_argument("--write", action="store_true", help="regenerate results.md")
    args = parser.parse_args()
    result = reproduce()
    if args.json:
        print(json.dumps(result, indent=2))
        return
    path = DATA / "results.md"
    content = report(result).encode("utf-8")
    if args.write:
        path.write_bytes(content)
    elif path.read_bytes() != content:
        raise ValueError(f"{path.name} differs from calculated results")
    print(
        f"OK: {len(result['members'])} members, {len(result['profiles'])} profiles, "
        f"{sum(m['runs'] for m in result['members'])} Runs"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))

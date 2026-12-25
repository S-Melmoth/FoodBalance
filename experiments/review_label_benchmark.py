"""Recalculate the label benchmark from saved predictions and visually audited references.

No API requests or dataset downloads. Run from any directory:
    python experiments/review_label_benchmark.py
"""
import csv
import html
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "label_benchmark_results"
RUN = ROOT / "production_5c6afab9adfd"
ORIGINAL = RUN / "original_metrics"
FIELDS = ("per_100g.calories_kcal", "per_serving.calories_kcal",
          "per_100g.protein_g", "per_serving.protein_g", "per_100g.fat_g",
          "per_serving.fat_g", "per_100g.carbs_g", "per_serving.carbs_g",
          "per_serving.mass_g")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def esc(value):
    return html.escape("" if value is None else str(value))


def evaluate():
    records = {}
    for line in (RUN / "responses.jsonl").read_text().splitlines():
        r = json.loads(line)
        records[r["id"]] = r
    overrides = json.loads((ROOT / "reference_overrides.json").read_text())
    audit = {(r["id"], r["field"]): r["reason"]
             for r in read_csv(ROOT / "reference_audit.csv")}
    rows = read_csv(ORIGINAL / "per_field.csv")
    groups = defaultdict(list)
    seen = set()
    for x in rows:
        id, field = x["id"], x["field"]
        seen.add((id, field))
        truth = float(x["reference"]) if x["reference"] else None
        excluded = x["excluded_reason"] or None
        if field in overrides.get(id, {}):
            truth = overrides[id][field]
            excluded = audit[id, field] if truth is None else None
        r = records[id]
        pred = None
        if r["status"] == "ok":
            basis, name = field.split(".")
            pred = (r["prediction"].get(basis) or {}).get(name)
        if truth is not None:
            status = "missing" if pred is None else (
                "correct" if math.isclose(truth, pred, rel_tol=0, abs_tol=1e-8) else "wrong")
        elif excluded:
            status = "excluded"
        else:
            status = "unannotated_prediction" if pred is not None else "unannotated"
        x.update(reference=truth, prediction=pred, status=status,
                 error_abs=abs(pred-truth) if truth is not None and pred is not None else None,
                 excluded_reason=excluded)
        groups[id].append(x)
    assert all((id, field) in seen for id, fields in overrides.items() for field in fields)
    assert set(groups) == set(records)
    images = []
    for id, fields in groups.items():
        r = records[id]
        n = sum(x["reference"] is not None for x in fields)
        correct = sum(x["status"] == "correct" for x in fields)
        images.append(dict(mode="production", id=id, status=r["status"],
                           reference_fields=n, correct_fields=correct,
                           exact_match=correct == n if n else None,
                           unannotated_predictions=sum(x["status"] == "unannotated_prediction" for x in fields),
                           latency_s=r["latency_s"]))
    metrics = []
    for field in ("ALL", *sorted(FIELDS)):
        scored = [x for x in rows if x["reference"] is not None and
                  (field == "ALL" or x["field"] == field)]
        n = len(scored)
        correct = sum(x["status"] == "correct" for x in scored)
        errors = [x["error_abs"] for x in scored if x["error_abs"] is not None]
        metrics.append(dict(field=field, n=n, correct=correct,
                            accuracy=correct/n if n else None,
                            numeric_coverage=len(errors)/n if n else None,
                            MAE=statistics.mean(errors) if errors else None))
    total = metrics[0]
    eligible = [i for i in images if i["reference_fields"]]
    ok = [i for i in images if i["status"] == "ok"]
    summary = dict(mode="production", selected=len(images), attempted=len(images), ok=len(ok),
                   api_errors=sum(i["status"] == "api_error" for i in images),
                   invalid_answers=sum(i["status"] == "invalid_response" for i in images),
                   scored_fields=total["n"], correct_fields=total["correct"],
                   field_accuracy=total["accuracy"], numeric_coverage=total["numeric_coverage"],
                   scored_images=len(eligible),
                   exact_match=sum(i["exact_match"] for i in eligible)/len(eligible),
                   unannotated_predictions=sum(i["unannotated_predictions"] for i in images),
                   median_latency_s_ok=statistics.median(i["latency_s"] for i in ok))
    write_csv(RUN / "per_field.csv", rows)
    write_csv(RUN / "per_image.csv", images)
    write_csv(RUN / "metrics.csv", metrics)
    write_csv(ROOT / "summary.csv", [summary])
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    source = (RUN / "report.html").read_text(encoding="utf-8")
    sections = re.findall(r"<section><h2>(.*?)</section>", source, re.S)
    image_map = {}
    for section in sections:
        id = section.split(" · ", 1)[0]
        uri = re.search(r'<img[^>]+src="(data:image/[^"]+)"', section)
        url = re.search(r'<a href="([^"]+)"', section)
        if uri:
            image_map[id] = (uri[1], html.unescape(url[1]) if url else "")
    assert set(groups) <= set(image_map)
    out = ["""<!doctype html><html lang="ru"><meta charset="utf-8"><title>FoodBalance — проверенные эталоны</title>
<style>body{font:15px system-ui,sans-serif;max-width:1500px;margin:30px auto;padding:0 20px;color:#172127}
section{border-top:1px solid #ddd;padding:22px 0}.layout{display:grid;grid-template-columns:minmax(200px,38%) 1fr;gap:24px;align-items:start}
img{width:100%;max-height:680px;object-fit:contain}table{border-collapse:collapse;width:100%;font-size:13px}
td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}.good{background:#e4f6e7}.bad{background:#ffe4e4}.review{background:#fff4d1}
pre{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:850px){.layout{display:block}}</style>
<h1>FoodBalance — проверенные эталоны</h1>
<p>NeuralDeep · gemma-4-31b · test Open Food Facts · свободный бюджет генерации</p>""",
           f'<p><b>Field accuracy: {summary["field_accuracy"]:.2%} ({total["correct"]}/{total["n"]}) · Exact match: {summary["exact_match"]:.2%} · Ответы: {len(ok)}/{len(images)}</b></p>',
           '<p>Зелёный — совпадение; красный — ошибка/пропуск; жёлтый — ручная проверка или исключение. Изменённые эталоны отмечены ★. Ручной аудит охватывает несовпадения, а не все поля датасета.</p>']
    for id, fields in groups.items():
        r = records[id]
        uri, url = image_map[id]
        out.append(f'<section><h2>{esc(id)} · {esc(r["status"])}</h2><a href="{esc(url)}">Open Food Facts · CC BY-SA 3.0</a>'
                   f'<div class="layout"><img loading="lazy" src="{uri}" alt="Фото этикетки"><div>'
                   '<table><thead><tr><th>Поле</th><th>Проверенный эталон</th><th>Gemma</th><th>OCR-разметка</th><th>Ревью / исключение</th></tr></thead><tbody>')
        for x in fields:
            cls = {"correct":"good","wrong":"bad","missing":"bad","excluded":"review","unannotated_prediction":"review"}.get(x["status"], "")
            reason = audit.get((id, x["field"]), x["excluded_reason"])
            field = ("★ " if (id, x["field"]) in audit else "") + x["field"]
            out.append(f'<tr class="{cls}"><td>{esc(field)}</td><td>{esc(x["reference"])}</td>'
                       f'<td>{esc(x["prediction"])}</td><td>{esc(x["raw_reference"])}</td><td>{esc(reason)}</td></tr>')
        out.append('</tbody></table><details><summary>Ответ модели и метаданные</summary><pre>'
                   + esc(json.dumps(r, ensure_ascii=False, indent=2)) + '</pre></details></div></div></section>')
    out.append("</html>")
    (RUN / "report_reviewed.html").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    evaluate()

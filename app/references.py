"""Curated reference notes with verifiable sources (WHO, PubMed, Compendium)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import NotRequired, TypedDict

WORKOUT_ACTIVITIES = json.loads(
    (Path(__file__).resolve().parents[1] / "data" / "workouts.json").read_text(encoding="utf-8")
)


def list_workout_activities() -> list[dict[str, object]]:
    return [
        {"id": key, "kind": item["kind"], "label": item["label"], "met": item["met"]}
        for key, item in WORKOUT_ACTIVITIES.items()
    ]


class Guideline(TypedDict):
    id: str
    title: str
    keywords: tuple[str, ...]
    summary: str
    source: str
    activities: NotRequired[list[dict[str, object]]]


GUIDELINES: tuple[Guideline, ...] = (
    {
        "id": "who_activity",
        "title": "ВОЗ: рекомендации по физической активности (взрослые 18–64 лет)",
        "keywords": (
            "активность", "тренировк", "кардио", "силов", "минут", "недел", "спорт", "нагрузк",
            "who", "physical", "activity", "cardio", "strength", "exercise", "workout", "aerobic",
        ),
        "summary": (
            "Ориентир для взрослых: 150–300 минут умеренной аэробной активности "
            "или 75–150 минут интенсивной в неделю (либо эквивалентная комбинация), "
            "плюс силовые упражнения на основные группы мышц не менее 2 дней в неделю."
        ),
        "source": "https://www.who.int/news-room/fact-sheets/detail/physical-activity",
    },
    {
        "id": "who_diet",
        "title": "ВОЗ: базовые принципы здорового питания",
        "keywords": (
            "питан", "рацион", "сахар", "соль", "овощ", "фрукт", "жир", "клетчат", "баланс",
            "diet", "nutrition", "sugar", "salt", "fat", "vegetable", "fruit", "fiber", "healthy",
        ),
        "summary": (
            "Справочные ориентиры ВОЗ: минимум 400 г овощей и фруктов в день (без учёта картофеля), "
            "менее 30% энергии из жиров (насыщенных — менее 10%, трансжиров — менее 1%), "
            "менее 10% энергии из свободных сахаров (предпочтительно менее 5%) и менее 5 г соли в день."
        ),
        "source": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
    },
    {
        "id": "protein_norm",
        "title": "Белок в рационе (справочные ориентиры)",
        "keywords": (
            "белок", "белк", "протеин", "бжу", "макро", "мышц",
            "protein", "macro", "muscle",
        ),
        "summary": (
            "По отчёту ВОЗ (TRS 935) безопасный уровень потребления белка для взрослых — около 0.83 г/кг "
            "веса в сутки. В спортивной литературе (позиция ISSN, Jäger et al., 2017) для людей с регулярными "
            "тренировками и целью поддержания/роста мышечной массы обычно указывают 1.4–2.0 г/кг в сутки. "
            "При заболеваниях почек и других состояниях нормы обсуждаются с врачом."
        ),
        "source": "https://www.who.int/publications/i/item/9241209356 | https://doi.org/10.1186/s12970-017-0177-8",
    },
    {
        "id": "mifflin_bmr",
        "title": "Расчёт базового обмена: формула Миффлина–Сан Жеора",
        "keywords": (
            "калори", "кбжу", "норм", "миффлин", "формул", "метабол", "обмен", "дефицит", "похуд",
            "mifflin", "bmr", "calorie", "deficit", "tdee", "energy",
        ),
        "summary": (
            "В FoodBalance дневные цели считаются по формуле Миффлина–Сан Жеора для взрослых 18–78 лет "
            "с коэффициентами активности 1.2–1.725, поправкой ±250 ккал к поддержанию веса и пропорцией "
            "БЖУ 20/30/50%. Похудение при ИМТ ниже 18.5 и расчётная норма ниже 1000 ккал блокируются."
        ),
        "source": "https://pubmed.ncbi.nlm.nih.gov/2305711/",
    },
    {
        "id": "compendium_met",
        "activities": list_workout_activities(),
        "title": "Compendium of Physical Activities: оценка расхода энергии (MET)",
        "keywords": (
            "met", "мет", "сжиг", "расход", "тренировк", "бег", "ходьб", "велосипед", "плаван", "силов",
            "compendium", "burn", "running", "walking", "cycling", "swimming",
        ),
        "summary": (
            "Дополнительный расход энергии сверх покоя оценивается по таблице MET (Net MET): "
            "ккал = (MET - 1) × вес_кг × (минуты / 60), поскольку базовый обмен (1 MET) уже учтён в дневной цели. "
            "Это средний популяционный ориентир без учёта индивидуального пульса, рельефа и техники."
        ),
        "source": "https://pacompendium.com/",
    },
)


def lookup_guidelines(topic: str, *, limit: int = 3) -> list[Guideline]:
    tokens = re.findall(r"[а-яёa-z0-9]+", topic.casefold().replace("ё", "е"))
    if not tokens:
        return list(GUIDELINES[:limit])
    scored = []
    for item in GUIDELINES:
        haystack = f"{item['title']} {item['summary']}".casefold().replace("ё", "е")
        score = 0
        for kw in item["keywords"]:
            if any((t == kw) or (len(kw) > 3 and len(t) >= 3 and (kw in t or t in kw)) for t in tokens):
                score += 2
        score += sum(1 for t in tokens if len(t) >= 3 and t in haystack)
        if score > 0:
            scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    if not scored:
        return list(GUIDELINES[:2])
    return [item for _, item in scored[:max(1, limit)]]

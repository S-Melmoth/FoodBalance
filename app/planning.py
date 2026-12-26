"""Build and verify a draft seven-day menu."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from .catalog import Catalog, CatalogItem, read_catalog
from .gemma import ModelResponseError, request_json
from .nutrition import (
    MIN_DAILY_CALORIES, NUTRIENTS, Questionnaire, daily_targets, is_finite_number,
    validate_macro_consistency,
)
from .records import DayPlan, MenuItem, WeekPlan
from .prompts import EXCLUSIONS_PROMPT, MEALS, MENU_PROMPT, WEEKDAYS, menu_schema

CALORIE_TOLERANCE = 0.10
MAX_EXTRA_PORTION_G = 1000
WEEK_MENU_TIMEOUT = 300

PEANUT = re.compile(r"\b(?:арахис[а-я]*|peanuts?)\b", re.IGNORECASE)
PEANUT_FREE = re.compile(
    r"\b(?:без\s+(?:добавления\s+)?арахис[а-я]*(?:\s+(?:паст[а-я]*|масл[а-я]*))?|peanut[- ]free)\b",
    re.IGNORECASE,
)
NUT_MIX = re.compile(r"\b(?:смес[а-я]*|микс[а-я]*|ассорти)\b.*\bорех[а-я]*\b", re.IGNORECASE)
_NO_EXCLUSIONS = {"нет", "нет ограничений", "без ограничений", "можно все"}
_EXCLUSION_SPLIT = re.compile(r"\s*[,;]\s*(?:и\s+)?|\s+и\s+", re.IGNORECASE)

_SPECIFIC_WALNUT = re.compile(r"\bгрецк\w*\s+орех\w*\b", re.IGNORECASE)
_ALL_NUTS = re.compile(r"\b(?:орех[а-я]*|tree\s*nuts?)\b", re.IGNORECASE)

# (trigger in user exclusions, item name stem pattern) for common allergens/groups.
_EXCLUSION_GROUPS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"\b(?:молок\w*|молочн\w*|молочк\w*|лактоз\w*|dairy|lactose|milk)\b", re.IGNORECASE),
     re.compile(r"\b(?:молок\w*|йогурт\w*|кефир\w*|творог\w*|сыр\w*|фет\w*|сметан\w*|сливк\w*|milk|yogurt|kefir|cheese|feta)\b", re.IGNORECASE)),
    (re.compile(r"\b(?:глютен\w*|пшениц\w*|пшеничн\w*|gluten|wheat)\b", re.IGNORECASE),
     re.compile(r"\b(?:пшеничн\w*|макарон\w*|хлеб\w*|лепешк\w*|булгур\w*|перловк\w*|ржан\w*|wheat|pasta|bread|bulgur|barley|rye)\b", re.IGNORECASE)),
    (re.compile(r"\b(?:рыб\w*|морепродукт\w*|fish|seafood)\b", re.IGNORECASE),
     re.compile(r"\b(?:рыб\w*|лосос\w*|треск\w*|тунец|тунц\w*|семг\w*|форел\w*|хек\w*|креветк\w*|кальмар\w*|salmon|cod|tuna|fish)\b", re.IGNORECASE)),
    (re.compile(r"\b(?:яйц\w*|яиц\w*|eggs?)\b", re.IGNORECASE),
     re.compile(r"\b(?:яйц\w*|яичн\w*|омлет\w*|eggs?)\b", re.IGNORECASE)),
    (re.compile(r"\b(?:соя|соев\w*|soy)\b", re.IGNORECASE),
     re.compile(r"\b(?:тофу|соев\w*|tofu|soy)\b", re.IGNORECASE)),
    (re.compile(r"\b(?:куриц\w*|курин\w*|курочк\w*|chicken)\b", re.IGNORECASE),
     re.compile(r"\b(?:куриц\w*|курин\w*|chicken)\b", re.IGNORECASE)),
    (re.compile(r"\b(?:индейк\w*|индейч\w*|turkey)\b", re.IGNORECASE),
     re.compile(r"\b(?:индейк\w*|индейч\w*|turkey)\b", re.IGNORECASE)),
    (re.compile(r"\b(?:говядин\w*|телятин\w*|beef)\b", re.IGNORECASE),
     re.compile(r"\b(?:говядин\w*|телятин\w*|beef)\b", re.IGNORECASE)),
    (re.compile(r"\b(?:гриб\w*|шампиньон\w*|mushrooms?)\b", re.IGNORECASE),
     re.compile(r"\b(?:гриб\w*|шампиньон\w*|mushrooms?)\b", re.IGNORECASE)),
    (_SPECIFIC_WALNUT, _SPECIFIC_WALNUT),
    (re.compile(r"\bwalnuts?\b", re.IGNORECASE), _SPECIFIC_WALNUT),
    (re.compile(r"\b(?:миндал\w*|almonds?)\b", re.IGNORECASE),
     re.compile(r"\b(?:миндал\w*|almonds?)\b", re.IGNORECASE)),
)
_ALL_NUTS_ITEMS = re.compile(r"\b(?:грецк\w*|миндал\w*|фундук\w*|кешью|фисташк\w*|орех\w*|walnuts?|almonds?)\b", re.IGNORECASE)


def _norm(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def merge_exclusions(saved: str, additional: str) -> str:
    """A weekly request may add restrictions but cannot remove profile restrictions."""
    if not isinstance(saved, str) or not isinstance(additional, str):
        raise ValueError("Перечисли исключения текстом.")
    items: dict[str, str] = {}
    for value in (saved, additional):
        for item in _EXCLUSION_SPLIT.split(value):
            key = _norm(item)
            if key and key != "-" and key not in _NO_EXCLUSIONS:
                items.setdefault(key, item.strip())
    return ", ".join(items.values())


def _prefilter_exclusions(items: dict[str, CatalogItem], exclusions: str) -> set[str]:
    if not exclusions:
        return set()
    normalized = _norm(exclusions)
    exclude_peanuts = PEANUT.search(exclusions) is not None
    active_patterns = [
        item_rx for trigger_rx, item_rx in _EXCLUSION_GROUPS if trigger_rx.search(normalized)
    ]
    if _ALL_NUTS.search(_SPECIFIC_WALNUT.sub("", normalized)):
        active_patterns.append(_ALL_NUTS_ITEMS)
    matched = set()
    for food_id, item in items.items():
        name_norm = _norm(item["name"])
        exact_match = re.search(r"\b" + re.escape(name_norm) + r"\b", normalized)
        contains_peanut = exclude_peanuts and PEANUT.search(PEANUT_FREE.sub("", item["name"]))
        if exact_match or contains_peanut or any(rx.search(name_norm) for rx in active_patterns):
            matched.add(food_id)
    return matched


def _allowed_items(items: dict[str, CatalogItem], excluded: set[str]) -> dict[str, CatalogItem]:
    return {
        food_id: item
        for food_id, item in items.items()
        if food_id not in excluded
        and excluded.isdisjoint(item.get("ingredients_g", ()))
        and excluded.isdisjoint(item.get("ingredient_ids", ()))
    }


def _read_extra_foods(
    entries: object, catalog: dict[str, CatalogItem], *, exclude_peanuts: bool = False
) -> tuple[dict[str, CatalogItem], dict[str, str]]:
    """Validate model-supplied foods and map catalog-name duplicates as aliases."""
    if entries is None:
        raw_entries: list[dict] = []
    elif isinstance(entries, list):
        raw_entries = entries
    else:
        raise ValueError("Описания дополнительных продуктов должны быть списком объектов.")
    catalog_by_name = {_norm(item["name"]): cid for cid, item in catalog.items()}
    extra_names: set[str] = set()
    extras: dict[str, CatalogItem] = {}
    aliases: dict[str, str] = {}

    for entry in raw_entries:
        if not isinstance(entry, dict) or entry.keys() != {"id", "name", "portion_g", "per_100g", "ingredient_ids"}:
            raise ValueError("У позиции вне справочника нужны название, порция, состав и КБЖУ.")
        food_id, name = entry["id"], entry["name"]
        if (
            not isinstance(food_id, str)
            or not re.fullmatch(r"extra_[a-z0-9_]+", food_id)
            or food_id in catalog
            or food_id in extras
            or food_id in aliases
        ):
            raise ValueError("Некорректный ID позиции вне справочника.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("У позиции вне справочника должно быть уникальное название.")
        norm_name = _norm(name)
        if norm_name in catalog_by_name:
            aliases[food_id] = catalog_by_name[norm_name]
            continue
        if norm_name in extra_names:
            raise ValueError("У позиции вне справочника должно быть уникальное название.")
        grams = entry["portion_g"]
        if not is_finite_number(grams) or not 0 < grams <= MAX_EXTRA_PORTION_G:
            raise ValueError(f"Некорректная порция для «{name}».")
        nutrients = entry["per_100g"]
        if (
            not isinstance(nutrients, dict)
            or nutrients.keys() != set(NUTRIENTS)
            or any(
                not is_finite_number(value) or not 0 <= value <= (900 if field == "calories_kcal" else 100)
                for field, value in nutrients.items()
            )
        ):
            raise ValueError(f"Некорректные КБЖУ на 100 г для «{name}».")
        validate_macro_consistency(nutrients, label=f"для «{name}»")
        if not isinstance(entry["ingredient_ids"], list) or not all(isinstance(i, str) for i in entry["ingredient_ids"]):
            raise ValueError(f"Некорректный состав для «{name}».")
        if exclude_peanuts and (PEANUT_FREE.search(name) or NUT_MIX.search(name)) and not entry["ingredient_ids"]:
            raise ValueError(f"Для «{name}» нужен список ингредиентов, чтобы проверить отсутствие арахиса.")

        extra_names.add(norm_name)
        extras[food_id] = {
            "id": food_id,
            "name": name.strip(),
            "nutrition_source": "model",
            "portion_g": grams,
            "per_100g": nutrients,
            "ingredient_ids": entry["ingredient_ids"],
        }

    atomic_ids = {food_id for food_id, item in catalog.items() if not item.get("ingredients_g")}
    atomic_ids.update(food_id for food_id, item in extras.items() if not item["ingredient_ids"])
    for item in extras.values():
        item["ingredient_ids"] = [aliases.get(ing, ing) for ing in item["ingredient_ids"]]
        if not set(item["ingredient_ids"]).issubset(atomic_ids):
            raise ValueError(f"Укажи состав «{item['name']}» через ID отдельных продуктов.")
    return extras, aliases


def _read_exclusions(
    result: dict, available: dict[str, CatalogItem], prefiltered: set[str], aliases: dict[str, str] | None = None
) -> set[str]:
    ids = result.get("excluded_ids")
    unresolved = result.get("unresolved_exclusions")
    if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
        raise ValueError("Не удалось проверить исключения из анкеты.")
    mapped_ids = {aliases[item] if aliases and item in aliases else item for item in ids}
    if (
        any(item not in available for item in mapped_ids)
        or not isinstance(unresolved, list)
        or any(not isinstance(item, str) or not item.strip() for item in unresolved)
    ):
        raise ValueError("Не удалось проверить исключения из анкеты.")
    if unresolved:
        raise RuntimeError(f"Уточни, какие продукты исключить: {', '.join(unresolved)}.")
    return mapped_ids | prefiltered


def _parse_portion(portion: object) -> tuple[object, object | None]:
    if isinstance(portion, str):
        return portion, None
    if isinstance(portion, dict) and portion.keys() == {"food_id", "grams"}:
        return portion["food_id"], portion["grams"]
    if isinstance(portion, list) and len(portion) == 2:
        return portion[0], portion[1]
    raise ValueError("Порция должна содержать ID блюда или ID и массу в граммах.")


def _max_portion_grams(item: CatalogItem) -> float:
    base = float(item["portion_g"])
    return max(3 * base, 1000.0) if item.get("nutrition_source") == "model" else 3 * base


def _round_grams(grams: float, base: float) -> float:
    step = 5.0 if base >= 25 else 1.0
    rounded = round(grams / step) * step
    return float(max(round(rounded, 1), 1.0))


_MEAL_CALORIE_SHARES = {"breakfast": 0.28, "lunch": 0.40, "dinner": 0.32}


def _fit_min_grams(item: CatalogItem, max_grams: float) -> float:
    base = float(item["portion_g"])
    raw = round(0.7 * base / 5) * 5.0 if base >= 20 else max(5.0, 0.7 * base)
    return min(max(raw, 5.0), max_grams)


def _fit_max_grams(item: CatalogItem) -> float:
    return min(_max_portion_grams(item), 2.0 * float(item["portion_g"]))


@dataclass
class _Portion:
    meal: str
    item: CatalogItem
    grams: float
    adjustable: bool
    base_g: float
    min_g: float
    max_g: float

    @classmethod
    def from_item(cls, meal: str, item: CatalogItem, grams: float | None) -> "_Portion":
        base = float(item["portion_g"])
        upper = _fit_max_grams(item)
        lower = _fit_min_grams(item, upper)
        initial = min(max(base, lower), upper) if grams is None else float(grams)
        return cls(meal, item, initial, grams is None, base, lower, upper)

    def clamp(self, grams: float) -> float:
        return min(max(grams, self.min_g), self.max_g)


def _sum_day_nutrition(entries: list[_Portion]) -> tuple[dict[str, float], dict[str, float]]:
    totals = dict.fromkeys(NUTRIENTS, 0.0)
    meal_kcal = dict.fromkeys(MEALS, 0.0)
    for entry in entries:
        per = entry.item["per_100g"]
        grams = entry.grams
        for nutrient, value in per.items():
            totals[nutrient] += value * grams / 100
        meal_kcal[entry.meal] += per["calories_kcal"] * grams / 100
    return totals, meal_kcal


def _day_loss(
    totals: dict[str, float],
    meal_kcal: dict[str, float],
    targets: dict[str, int],
    adjustable: list[_Portion],
) -> float:
    """Prioritize daily calories, then penalize macro, meal and portion deviations."""
    target_kcal = max(targets["calories_kcal"], 1)
    cal_err = ((totals["calories_kcal"] - targets["calories_kcal"]) / target_kcal) ** 2
    macro_err = sum(
        ((totals[n] - targets[n]) / max(targets[n], 1)) ** 2 for n in ("protein_g", "fat_g", "carbs_g")
    )
    meal_err = sum(
        ((meal_kcal[m] - targets["calories_kcal"] * share) / target_kcal) ** 2
        for m, share in _MEAL_CALORIE_SHARES.items()
    )
    portion_err = sum(
        ((entry.grams - entry.base_g) / max(entry.base_g, 1)) ** 2 for entry in adjustable
    ) / len(adjustable)
    return cal_err + 0.15 * macro_err + 0.12 * meal_err + 0.04 * portion_err


def _initialize_portions(
    entries: list[_Portion], adjustable: list[_Portion], target_kcal: int
) -> tuple[dict[str, float], dict[str, float]]:
    totals, meal_kcal = _sum_day_nutrition(entries)
    base_kcal = totals["calories_kcal"]
    if base_kcal > 0 and target_kcal > 0:
        scale = target_kcal / base_kcal
        for entry in adjustable:
            scaled = _round_grams(entry.grams * scale, entry.base_g)
            entry.grams = entry.clamp(scaled)
        totals, meal_kcal = _sum_day_nutrition(entries)
    return totals, meal_kcal


def _fit_day_grams(entries: list[_Portion], targets: dict[str, int]) -> None:
    """Adjust only unspecified portions in steps of decreasing size."""
    adjustable = [entry for entry in entries if entry.adjustable]
    if not adjustable:
        return

    totals, meal_kcal = _initialize_portions(entries, adjustable, targets["calories_kcal"])
    best_loss = _day_loss(totals, meal_kcal, targets, adjustable)
    for step in (25, 10, 5):
        for _ in range(15):
            previous_loss = best_loss
            for entry in adjustable:
                current = entry.grams
                best_grams = current
                for candidate in (current + step, current - step):
                    grams = entry.clamp(candidate)
                    if grams == current:
                        continue
                    entry.grams = grams
                    totals, meal_kcal = _sum_day_nutrition(entries)
                    loss = _day_loss(totals, meal_kcal, targets, adjustable)
                    if loss + 1e-12 < best_loss:
                        best_loss, best_grams = loss, grams
                entry.grams = best_grams
            if best_loss == previous_loss:
                break


def _parse_day(
    day: object,
    options: dict[str, CatalogItem],
    known_items: dict[str, CatalogItem],
    aliases: dict[str, str] | None = None,
) -> list[_Portion]:
    if not isinstance(day, dict) or day.keys() != set(MEALS):
        raise ValueError("Каждый день должен содержать завтрак, обед и ужин.")

    parsed_entries: list[_Portion] = []
    for meal in MEALS:
        portions = day[meal]
        if not isinstance(portions, list) or not 1 <= len(portions) <= 4:
            raise ValueError(f"Нужно от одной до четырех позиций за прием пищи ({meal}).")
        seen = set()

        for portion in portions:
            food_id, grams = _parse_portion(portion)
            if aliases and isinstance(food_id, str):
                food_id = aliases.get(food_id, food_id)
            if not isinstance(food_id, str) or food_id not in known_items:
                raise ValueError("Выбрана позиция без данных о составе и КБЖУ.")
            if food_id not in options:
                raise ValueError(f"«{known_items[food_id]['name']}» нарушает исключения из анкеты.")
            if food_id in seen:
                raise ValueError(f"Позиция '{food_id}' повторяется в одном приеме пищи.")
            seen.add(food_id)

            item = options[food_id]
            if grams is not None:
                max_grams = _max_portion_grams(item)
                if not is_finite_number(grams) or not 0 < grams <= max_grams:
                    raise ValueError(f"Некорректная масса порции для '{food_id}'.")

            parsed_entries.append(_Portion.from_item(meal, item, grams))

    return parsed_entries


def _calculate_day(
    entries: list[_Portion],
    targets: dict[str, int],
    weekday: str,
) -> DayPlan:
    _fit_day_grams(entries, targets)

    meals: dict[str, list[MenuItem]] = {meal: [] for meal in MEALS}
    meal_subtotals: dict[str, dict[str, float]] = {meal: dict.fromkeys(NUTRIENTS, 0.0) for meal in MEALS}
    totals = dict.fromkeys(NUTRIENTS, 0.0)

    for entry in entries:
        meal = entry.meal
        item = entry.item
        grams = round(float(entry.grams), 1)
        if grams.is_integer():
            grams = int(grams)

        meal_item: MenuItem = {"id": item["id"], "name": item["name"], "mass_g": grams}
        if item.get("nutrition_source") == "model":
            meal_item["nutrition_source"] = "model"
            meal_item["per_100g"] = item["per_100g"]
        meals[meal].append(meal_item)
        for nutrient, value in item["per_100g"].items():
            delta = value * grams / 100
            meal_subtotals[meal][nutrient] += delta
            totals[nutrient] += delta

    meal_totals = {
        meal: {nutrient: round(value, 1) for nutrient, value in meal_subtotals[meal].items()}
        for meal in MEALS
    }

    difference = {nutrient: round(totals[nutrient] - targets[nutrient], 1) for nutrient in NUTRIENTS}
    calories = totals["calories_kcal"]
    within_calories = (
        calories >= MIN_DAILY_CALORIES
        and abs(calories - targets["calories_kcal"]) <= targets["calories_kcal"] * CALORIE_TOLERANCE
    )
    return {
        "weekday": weekday,
        "meals": meals,
        "meal_totals": meal_totals,
        "totals": {nutrient: round(value, 1) for nutrient, value in totals.items()},
        "difference_from_target": difference,
        "within_calorie_tolerance": within_calories,
    }


def _ordered_days(days: list[dict]) -> list[tuple[str, dict]]:
    if all(isinstance(day, dict) and "weekday" not in day for day in days):
        return list(zip(WEEKDAYS, days, strict=True))
    by_weekday = {}
    for day in days:
        if not isinstance(day, dict) or not isinstance(day.get("weekday"), str):
            raise ValueError("У каждого дня недели должен быть указан день.")
        weekday = day["weekday"]
        if weekday not in WEEKDAYS or weekday in by_weekday:
            raise ValueError("Каждый день с понедельника по воскресенье должен встречаться ровно один раз.")
        by_weekday[weekday] = {key: value for key, value in day.items() if key != "weekday"}
    return [(weekday, by_weekday[weekday]) for weekday in WEEKDAYS]


def plan_week(answers: Questionnaire, *, respond: Callable[[str], object] | None = None) -> WeekPlan:
    return plan_week_from_targets(
        daily_targets(answers),
        food_preferences=answers.food_preferences,
        food_exclusions=answers.food_exclusions,
        preferred_food_ids=answers.preferred_food_ids,
        excluded_food_ids=answers.excluded_food_ids,
        respond=respond,
    )


def _compact_catalog_item(item: CatalogItem) -> dict:
    per = item["per_100g"]
    compact: dict[str, object] = {
        "id": item["id"],
        "name": item["name"],
        "g": round(item["portion_g"]),
        "kcal": round(per["calories_kcal"]),
        "p": round(per["protein_g"], 1),
        "f": round(per["fat_g"], 1),
        "c": round(per["carbs_g"], 1),
    }
    if item.get("ingredients_g"):
        compact["ing"] = list(item["ingredients_g"])
    return compact


MAX_REPAIR_RESULT_CHARS = 12_000


def _request_week(
    model_input: dict,
    respond: Callable[[str], object] | None,
    *,
    weekdays: tuple[str, ...] = WEEKDAYS,
    repair_error: str | None = None,
    previous_result: object = None,
) -> object:
    exclusions = model_input.get("food_exclusions")
    prompt = MENU_PROMPT
    if weekdays != WEEKDAYS:
        prompt = prompt.replace("Составь черновик меню на семь дней", "Составь черновик меню только для перечисленных дней")
        prompt = prompt.replace("ровно 7 объектов", f"ровно {len(weekdays)} объектов")
        prompt += "\nВерни меню только для этих дней недели, в указанном порядке: " + ", ".join(weekdays) + "."
    if exclusions:
        prompt += EXCLUSIONS_PROMPT
    if repair_error:
        prompt += f"\n\nПредыдущая попытка не прошла проверку: {repair_error}"
        if previous_result is not None:
            raw = json.dumps(previous_result, ensure_ascii=False, separators=(",", ":"))
            snippet = raw if len(raw) <= MAX_REPAIR_RESULT_CHARS else raw[:MAX_REPAIR_RESULT_CHARS]
            label = "Предыдущий ответ" if len(raw) <= MAX_REPAIR_RESULT_CHARS else "Предыдущий ответ (фрагмент)"
            prompt += f"\n{label}: {snippet}"
        prompt += "\nИсправь ответ и строго соблюдай схему и исключения."
    query = f"{prompt}\n\n{json.dumps(model_input, ensure_ascii=False, separators=(',', ':'))}"
    if respond is not None:
        return respond(query)
    return request_json(
        query, operation="weekly_menu", max_tokens=8192,
        response_schema=menu_schema(bool(exclusions), weekdays), timeout=WEEK_MENU_TIMEOUT,
    )


def _request_week_chunked(
    model_input: dict,
    respond: Callable[[str], object] | None,
    *,
    repair_error: str | None = None,
    previous_result: object = None,
) -> dict:
    """Regenerate the menu in smaller pieces when a full-week response is truncated."""
    combined: dict[str, object] = {"days": [], "extra_foods": []}
    if "food_exclusions" in model_input:
        combined["excluded_ids"] = []
        combined["unresolved_exclusions"] = []
    seen_extras: set[str] = set()
    for start in range(0, len(WEEKDAYS), 2):
        chunk = tuple(WEEKDAYS[start:start + 2])
        chunk_input = {**model_input, "requested_weekdays": list(chunk)}
        result = _request_week(
            chunk_input, respond, weekdays=chunk, repair_error=repair_error,
            previous_result=previous_result,
        )
        if not isinstance(result, dict):
            raise ModelResponseError("Сервис вернул некорректный ответ для части меню.")
        combined["days"].extend(result.get("days", []))
        for item in result.get("extra_foods", []):
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"] not in seen_extras:
                seen_extras.add(item["id"])
                combined["extra_foods"].append(item)
        if "excluded_ids" in combined:
            combined["excluded_ids"].extend(result.get("excluded_ids", []))
            combined["unresolved_exclusions"].extend(result.get("unresolved_exclusions", []))
    if "excluded_ids" in combined:
        combined["excluded_ids"] = list(dict.fromkeys(combined["excluded_ids"]))
        combined["unresolved_exclusions"] = list(dict.fromkeys(combined["unresolved_exclusions"]))
    return combined


def _request_week_resilient(
    model_input: dict,
    respond: Callable[[str], object] | None,
    *,
    repair_error: str | None = None,
    previous_result: object = None,
) -> object:
    try:
        return _request_week(
            model_input, respond, repair_error=repair_error, previous_result=previous_result
        )
    except ModelResponseError as error:
        if "лимиту токенов" not in str(error).lower():
            raise
        return _request_week_chunked(
            model_input, respond, repair_error="Полный ответ на семь дней оборвался по лимиту токенов.",
            previous_result=previous_result,
        )


class MenuValidationError(RuntimeError):
    """Raised when a model response fails menu schema, catalog, or exclusion checks."""


def _build_week(
    result: object, catalog: Catalog, targets: dict[str, int], exclusions: str,
    excluded: set[str], prefiltered: set[str],
) -> WeekPlan:
    required_fields = {"days", "excluded_ids", "unresolved_exclusions"} if exclusions else {"days"}
    if (
        not isinstance(result, dict)
        or result.keys() - {"extra_foods"} != required_fields
        or not isinstance(result["days"], list)
        or len(result["days"]) != 7
    ):
        raise MenuValidationError("Не удалось составить меню ровно на семь дней.")

    try:
        exclude_peanuts = bool(PEANUT.search(exclusions) or "peanut_butter" in excluded)
        extra_foods, aliases = _read_extra_foods(
            result.get("extra_foods", []), catalog.items, exclude_peanuts=exclude_peanuts
        )
        known_items = {**catalog.items, **extra_foods}
        if exclusions:
            prefiltered = prefiltered | _prefilter_exclusions(extra_foods, exclusions)
        resolved = _read_exclusions(result, known_items, prefiltered, aliases) if exclusions else set()
        allowed = _allowed_items(known_items, excluded | resolved)
        if not allowed:
            raise ValueError("После исключений не осталось блюд для меню.")
        days = []
        for weekday, day in _ordered_days(result["days"]):
            entries = _parse_day(day, allowed, known_items, aliases)
            days.append(_calculate_day(entries, targets, weekday))
    except ValueError as error:
        raise MenuValidationError(f"Не удалось проверить меню. {error}") from error

    plan: WeekPlan = {"daily_targets": targets, "catalog_source": catalog.source, "days": days}
    if resolved:
        plan["excluded_foods"] = sorted(known_items[food_id]["name"] for food_id in resolved)
    elif exclusions:
        plan["excluded_notes"] = exclusions
    return plan


def plan_week_from_targets(
    targets: dict[str, int],
    *,
    food_preferences: str = "",
    food_exclusions: str = "",
    preferred_food_ids: tuple[str, ...] = (),
    excluded_food_ids: tuple[str, ...] = (),
    respond: Callable[[str], object] | None = None,
) -> WeekPlan:
    catalog = read_catalog()
    excluded = set(excluded_food_ids)
    preferred = set(preferred_food_ids)
    if (excluded | preferred) - catalog.items.keys():
        raise ValueError("Укажи предпочтения и исключения через ID из справочника.")

    exclusions = food_exclusions.strip()
    if _norm(exclusions) in _NO_EXCLUSIONS:
        exclusions = ""

    prefiltered = _prefilter_exclusions(catalog.items, exclusions)
    options = _allowed_items(catalog.items, excluded | prefiltered)
    model_input: dict[str, object] = {
        "daily_targets": targets,
        "preferred_ids": sorted(preferred & options.keys()),
        "food_preferences": food_preferences.strip(),
        "catalog": [_compact_catalog_item(item) for item in options.values()],
    }
    if excluded or prefiltered:
        model_input["excluded_catalog"] = {
            food_id: item["name"] for food_id, item in catalog.items.items() if food_id not in options
        }
    if exclusions:
        model_input["food_exclusions"] = exclusions
    result = _request_week_resilient(model_input, respond)
    try:
        return _build_week(result, catalog, targets, exclusions, excluded, prefiltered)
    except MenuValidationError as first_error:
        repaired = _request_week_resilient(
            model_input, respond, repair_error=str(first_error), previous_result=result
        )
        return _build_week(repaired, catalog, targets, exclusions, excluded, prefiltered)

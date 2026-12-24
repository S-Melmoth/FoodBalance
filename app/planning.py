"""Build and verify a draft seven-day menu."""

import json
import math
import re
from collections.abc import Callable

from .catalog import read_catalog
from .gemma import request_json
from .nutrition import MIN_DAILY_CALORIES, NUTRIENTS, Questionnaire, daily_targets
from .prompts import EXCLUSIONS_PROMPT, MEALS, MENU_PROMPT, WEEKDAYS, menu_schema

CALORIE_TOLERANCE = 0.10

PEANUT = re.compile(r"\b(?:арахис[а-я]*|peanuts?)\b", re.IGNORECASE)
PEANUT_FREE = re.compile(
    r"\b(?:без\s+(?:добавления\s+)?арахис[а-я]*(?:\s+(?:паст[а-я]*|масл[а-я]*))?|peanut[- ]free)\b",
    re.IGNORECASE,
)
NUT_MIX = re.compile(r"\b(?:смес[а-я]*|микс[а-я]*|ассорти)\b.*\bорех[а-я]*\b", re.IGNORECASE)
_NO_EXCLUSIONS = {"нет", "нет ограничений", "без ограничений", "можно все"}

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
    items = {}
    for value in (saved, additional):
        for item in value.split(","):
            key = _norm(item)
            if key and key != "-" and key not in _NO_EXCLUSIONS:
                items.setdefault(key, item.strip())
    return ", ".join(items.values())


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _prefilter_exclusions(items: dict[str, dict], exclusions: str) -> set[str]:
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


def _allowed_items(items: dict[str, dict], excluded: set[str]) -> dict[str, dict]:
    return {
        food_id: item
        for food_id, item in items.items()
        if food_id not in excluded
        and excluded.isdisjoint(item.get("ingredients_g", ()))
        and excluded.isdisjoint(item.get("ingredient_ids", ()))
    }


def _coerce_extra_list(entries: object) -> list[dict]:
    if entries is None:
        return []
    if isinstance(entries, dict):
        if "id" in entries:
            return [entries]
        result = []
        for food_id, entry in entries.items():
            if not isinstance(entry, dict) or entry.get("id", food_id) != food_id:
                raise ValueError("Некорректное описание позиции вне справочника.")
            result.append({**entry, "id": food_id})
        return result
    if not isinstance(entries, list):
        raise ValueError("Описания дополнительных продуктов должны быть списком объектов.")
    return entries


def _read_extra_foods(
    entries: object, catalog: dict[str, dict], *, exclude_peanuts: bool = False
) -> tuple[dict[str, dict], dict[str, str]]:
    """Validate model-supplied foods and map catalog-name duplicates as aliases."""
    raw_entries = _coerce_extra_list(entries)
    catalog_by_name = {_norm(item["name"]): cid for cid, item in catalog.items()}
    extra_names: set[str] = set()
    extras: dict[str, dict] = {}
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
        if not _is_finite_number(grams) or grams <= 0:
            raise ValueError(f"Некорректная порция для «{name}».")
        nutrients = entry["per_100g"]
        if (
            not isinstance(nutrients, dict)
            or nutrients.keys() != set(NUTRIENTS)
            or any(
                not _is_finite_number(value) or not 0 <= value <= (900 if field == "calories_kcal" else 100)
                for field, value in nutrients.items()
            )
        ):
            raise ValueError(f"Некорректные КБЖУ на 100 г для «{name}».")
        if not isinstance(entry["ingredient_ids"], list) or not all(isinstance(i, str) for i in entry["ingredient_ids"]):
            raise ValueError(f"Некорректный состав для «{name}».")
        if exclude_peanuts and (PEANUT_FREE.search(name) or NUT_MIX.search(name)) and not entry["ingredient_ids"]:
            raise ValueError(f"Для «{name}» нужен список ингредиентов, чтобы проверить отсутствие арахиса.")

        extra_names.add(norm_name)
        extras[food_id] = {**entry, "name": name.strip(), "nutrition_source": "model"}

    atomic_ids = {food_id for food_id, item in catalog.items() if not item.get("ingredients_g")}
    atomic_ids.update(food_id for food_id, item in extras.items() if not item["ingredient_ids"])
    for item in extras.values():
        item["ingredient_ids"] = [aliases.get(ing, ing) for ing in item["ingredient_ids"]]
        if not set(item["ingredient_ids"]).issubset(atomic_ids):
            raise ValueError(f"Укажи состав «{item['name']}» через ID отдельных продуктов.")
    return extras, aliases


def _read_exclusions(
    result: dict, available: dict[str, dict], prefiltered: set[str], aliases: dict[str, str] | None = None
) -> set[str]:
    ids = result.get("excluded_ids")
    unresolved = result.get("unresolved_exclusions")
    if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
        raise RuntimeError("Не удалось проверить исключения из анкеты.")
    mapped_ids = [aliases.get(item, item) if aliases else item for item in ids]
    if (
        any(item not in available for item in mapped_ids)
        or not isinstance(unresolved, list)
        or any(not isinstance(item, str) or not item.strip() for item in unresolved)
    ):
        raise RuntimeError("Не удалось проверить исключения из анкеты.")
    if unresolved:
        raise RuntimeError(f"Уточни, какие продукты исключить: {', '.join(unresolved)}.")
    return set(mapped_ids) | prefiltered


def _parse_portion(portion: object) -> tuple[object, object | None]:
    if isinstance(portion, str):
        return portion, None
    if isinstance(portion, dict) and portion.keys() == {"food_id", "grams"}:
        return portion["food_id"], portion["grams"]
    if isinstance(portion, list) and len(portion) == 2:
        return portion[0], portion[1]
    raise ValueError("Порция должна содержать ID блюда или ID и массу в граммах.")


def _max_portion_grams(item: dict) -> float:
    base = float(item["portion_g"])
    return max(3 * base, 1000.0) if item.get("nutrition_source") == "model" else 3 * base


def _round_grams(grams: float, base: float) -> float:
    step = 5.0 if base >= 25 else 1.0
    rounded = round(grams / step) * step
    return float(max(round(rounded, 1), 1.0))


_MEAL_CALORIE_SHARES = {"breakfast": 0.28, "lunch": 0.40, "dinner": 0.32}


def _fit_min_grams(item: dict, max_grams: float) -> float:
    base = float(item["portion_g"])
    raw = round(0.7 * base / 5) * 5 if base >= 20 else max(5.0, 0.7 * base)
    return min(max(raw, 5.0), max_grams)


def _fit_max_grams(item: dict) -> float:
    return min(_max_portion_grams(item), 2.0 * float(item["portion_g"]))


def _sum_day_nutrition(entries: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    totals = dict.fromkeys(NUTRIENTS, 0.0)
    meal_kcal = dict.fromkeys(MEALS, 0.0)
    for entry in entries:
        per = entry["item"]["per_100g"]
        grams = entry["grams"]
        for nutrient, value in per.items():
            totals[nutrient] += value * grams / 100
        meal_kcal[entry["meal"]] += per["calories_kcal"] * grams / 100
    return totals, meal_kcal


def _day_loss(
    totals: dict[str, float],
    meal_kcal: dict[str, float],
    targets: dict[str, int],
    adjustable: list[dict],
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
        ((entry["grams"] - entry["base_g"]) / max(entry["base_g"], 1)) ** 2 for entry in adjustable
    ) / len(adjustable)
    return cal_err + 0.15 * macro_err + 0.12 * meal_err + 0.04 * portion_err


def _initialize_portions(
    entries: list[dict], adjustable: list[dict], target_kcal: int
) -> tuple[dict[str, float], dict[str, float]]:
    for entry in entries:
        item = entry["item"]
        base_g = float(item["portion_g"])
        max_g = _fit_max_grams(item)
        min_g = _fit_min_grams(item, max_g)
        entry["base_g"] = base_g
        entry["min_g"] = min_g
        entry["max_g"] = max_g
        if entry["grams"] is None:
            entry["grams"] = min(max(base_g, min_g), max_g)
        else:
            entry["grams"] = float(entry["grams"])

    totals, meal_kcal = _sum_day_nutrition(entries)
    base_kcal = totals["calories_kcal"]
    if base_kcal > 0 and target_kcal > 0:
        scale = target_kcal / base_kcal
        for entry in adjustable:
            scaled = _round_grams(entry["grams"] * scale, entry["base_g"])
            entry["grams"] = min(max(scaled, entry["min_g"]), entry["max_g"])
        totals, meal_kcal = _sum_day_nutrition(entries)
    return totals, meal_kcal


def _fit_day_grams(entries: list[dict], targets: dict[str, int]) -> None:
    """Scale missing portions to the calorie target, then refine them one at a time."""
    adjustable = [entry for entry in entries if entry["grams"] is None]
    if not adjustable:
        return

    totals, meal_kcal = _initialize_portions(entries, adjustable, targets["calories_kcal"])
    best_loss = _day_loss(totals, meal_kcal, targets, adjustable)
    # Try both directions for each portion, starting with coarse steps.
    for step in (25.0, 10.0, 5.0):
        for _ in range(15):
            improved = False
            for entry in adjustable:
                per_100g = entry["item"]["per_100g"]
                meal = entry["meal"]
                current_g = entry["grams"]
                best_change = None
                for delta in (step, -step):
                    candidate_g = min(max(current_g + delta, entry["min_g"]), entry["max_g"])
                    change_g = candidate_g - current_g
                    if change_g == 0:
                        continue
                    new_totals = {n: totals[n] + per_100g[n] * change_g / 100 for n in NUTRIENTS}
                    new_meal_kcal = dict(meal_kcal)
                    new_meal_kcal[meal] += per_100g["calories_kcal"] * change_g / 100
                    # The loss includes a penalty for changing the portion itself.
                    entry["grams"] = candidate_g
                    loss = _day_loss(new_totals, new_meal_kcal, targets, adjustable)
                    entry["grams"] = current_g
                    if loss + 1e-12 < best_loss:
                        best_loss = loss
                        best_change = (candidate_g, new_totals, new_meal_kcal)
                if best_change is not None:
                    entry["grams"], totals, meal_kcal = best_change
                    improved = True
            if not improved:
                break


def _parse_day(
    day: object,
    options: dict[str, dict],
    known_items: dict[str, dict],
    aliases: dict[str, str] | None = None,
) -> list[dict]:
    if not isinstance(day, dict) or day.keys() != set(MEALS):
        raise ValueError("Каждый день должен содержать завтрак, обед и ужин.")

    parsed_entries: list[dict] = []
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
                if not _is_finite_number(grams) or not 0 < grams <= max_grams:
                    raise ValueError(f"Некорректная масса порции для '{food_id}'.")

            parsed_entries.append({"meal": meal, "food_id": food_id, "item": item, "grams": grams})

    return parsed_entries


def _calculate_day(
    entries: list[dict],
    targets: dict[str, int],
    weekday: str,
) -> dict:
    """Fit the missing weights, then calculate totals from the displayed portions."""
    _fit_day_grams(entries, targets)

    meals: dict[str, list[dict]] = {meal: [] for meal in MEALS}
    meal_subtotals: dict[str, dict[str, float]] = {meal: dict.fromkeys(NUTRIENTS, 0.0) for meal in MEALS}
    totals = dict.fromkeys(NUTRIENTS, 0.0)

    for entry in entries:
        meal = entry["meal"]
        food_id = entry["food_id"]
        item = entry["item"]
        grams = round(float(entry["grams"]), 1)
        if grams.is_integer():
            grams = int(grams)

        meal_item = {"id": food_id, "name": item["name"], "mass_g": grams}
        if item.get("nutrition_source") == "model":
            meal_item.update(nutrition_source="model", per_100g=item["per_100g"])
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


def plan_week(answers: Questionnaire, *, respond: Callable[[str], object] | None = None) -> dict:
    """Generate and validate one draft menu using a single LLM request."""
    return plan_week_from_targets(
        daily_targets(answers),
        food_preferences=answers.food_preferences,
        food_exclusions=answers.food_exclusions,
        preferred_food_ids=answers.preferred_food_ids,
        excluded_food_ids=answers.excluded_food_ids,
        respond=respond,
    )


def _compact_catalog_item(item: dict) -> dict:
    """Shrink catalog item fields sent to the LLM while preserving nutrition and ingredients."""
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


def plan_week_from_targets(
    targets: dict[str, int],
    *,
    food_preferences: str = "",
    food_exclusions: str = "",
    preferred_food_ids: tuple[str, ...] = (),
    excluded_food_ids: tuple[str, ...] = (),
    respond: Callable[[str], object] | None = None,
) -> dict:
    """Generate a menu using previously calculated targets."""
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
    prompt = MENU_PROMPT
    if exclusions:
        prompt += EXCLUSIONS_PROMPT
    schema = menu_schema(bool(exclusions))
    query = f"{prompt}\n\n{json.dumps(model_input, ensure_ascii=False, separators=(',', ':'))}"
    result = (
        request_json(query, operation="weekly_menu", max_tokens=8192, response_schema=schema, timeout=180)
        if respond is None
        else respond(query)
    )

    required_fields = {"days", "excluded_ids", "unresolved_exclusions"} if exclusions else {"days"}
    if (
        not isinstance(result, dict)
        or result.keys() - {"extra_foods"} != required_fields
        or not isinstance(result["days"], list)
        or len(result["days"]) != 7
    ):
        raise RuntimeError("Не удалось составить меню ровно на семь дней.")

    try:
        exclude_peanuts = bool(PEANUT.search(exclusions) or "peanut_butter" in excluded)
        extra_foods, aliases = _read_extra_foods(
            result.get("extra_foods", []), catalog.items, exclude_peanuts=exclude_peanuts
        )
        known_items = {**catalog.items, **extra_foods}
        if exclusions:
            prefiltered |= _prefilter_exclusions(extra_foods, exclusions)
        resolved = _read_exclusions(result, known_items, prefiltered, aliases) if exclusions else set()
        allowed = _allowed_items(known_items, excluded | resolved)
        if not allowed:
            raise ValueError("После исключений не осталось блюд для меню.")
        days = []
        for weekday, day in _ordered_days(result["days"]):
            entries = _parse_day(day, allowed, known_items, aliases)
            days.append(_calculate_day(entries, targets, weekday))
    except ValueError as error:
        raise RuntimeError(f"Не удалось проверить меню. {error}") from error

    plan: dict[str, object] = {"daily_targets": targets, "catalog_source": catalog.source, "days": days}
    if resolved:
        plan["excluded_foods"] = sorted(known_items[food_id]["name"] for food_id in resolved)
    elif exclusions:
        plan["excluded_notes"] = exclusions
    return plan

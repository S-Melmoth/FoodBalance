"""Build and verify a draft seven-day menu."""

from collections.abc import Callable
import json
import math
import re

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


def _norm(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _prefilter_exclusions(items: dict[str, dict], exclusions: str) -> set[str]:
    if not exclusions:
        return set()
    normalized = _norm(exclusions)
    exclude_peanuts = PEANUT.search(exclusions) is not None
    matched = set()
    for food_id, item in items.items():
        name_norm = _norm(item["name"])
        if re.search(r"\b" + re.escape(name_norm) + r"\b", normalized):
            matched.add(food_id)
        elif exclude_peanuts and PEANUT.search(PEANUT_FREE.sub("", item["name"])):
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


def _parse_portion(portion: object) -> tuple[object, object]:
    if isinstance(portion, dict) and portion.keys() == {"food_id", "grams"}:
        return portion["food_id"], portion["grams"]
    if isinstance(portion, list) and len(portion) == 2:
        return portion[0], portion[1]
    raise ValueError("Порция должна содержать ID и массу в граммах.")


def _calculate_day(
    day: object,
    options: dict[str, dict],
    targets: dict[str, int],
    known_items: dict[str, dict],
    weekday: str,
    aliases: dict[str, str] | None = None,
) -> dict:
    if not isinstance(day, dict) or day.keys() != set(MEALS):
        raise ValueError("Каждый день должен содержать завтрак, обед и ужин.")
    meals = {}
    meal_totals = {}
    totals = dict.fromkeys(NUTRIENTS, 0.0)

    for meal in MEALS:
        portions = day[meal]
        if not isinstance(portions, list) or not 1 <= len(portions) <= 4:
            raise ValueError(f"Нужно от одной до четырех позиций за прием пищи ({meal}).")
        meals[meal] = []
        subtotal = dict.fromkeys(NUTRIENTS, 0.0)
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
            max_grams = max(3 * item["portion_g"], 1000) if item.get("nutrition_source") == "model" else 3 * item["portion_g"]
            if not _is_finite_number(grams) or not 0 < grams <= max_grams:
                raise ValueError(f"Некорректная масса порции для '{food_id}'.")

            meal_item = {"id": food_id, "name": item["name"], "mass_g": grams}
            if item.get("nutrition_source") == "model":
                meal_item.update(nutrition_source="model", per_100g=item["per_100g"])
            meals[meal].append(meal_item)
            for nutrient, value in item["per_100g"].items():
                subtotal[nutrient] += value * grams / 100

        meal_totals[meal] = {nutrient: round(value, 1) for nutrient, value in subtotal.items()}
        for nutrient, value in subtotal.items():
            totals[nutrient] += value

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
        "catalog": list(options.values()),
    }
    if excluded or prefiltered:
        model_input["excluded_catalog"] = {
            food_id: item["name"] for food_id, item in catalog.items.items() if food_id not in options
        }
    prompt = MENU_PROMPT
    if exclusions:
        model_input["food_exclusions"] = exclusions
        prompt += EXCLUSIONS_PROMPT

    schema = menu_schema(bool(exclusions))
    query = f"{prompt}\n\n{json.dumps(model_input, ensure_ascii=False)}"
    result = (
        request_json(query, max_tokens=8192, response_schema=schema, timeout=180)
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
        days = [
            _calculate_day(day, allowed, targets, known_items, weekday, aliases)
            for weekday, day in _ordered_days(result["days"])
        ]
    except ValueError as error:
        raise RuntimeError(f"Не удалось проверить меню. {error}") from error

    plan: dict[str, object] = {"daily_targets": targets, "catalog_source": catalog.source, "days": days}
    if resolved:
        plan["excluded_foods"] = sorted(known_items[food_id]["name"] for food_id in resolved)
    elif exclusions:
        plan["excluded_notes"] = exclusions
    return plan

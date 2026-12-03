"""Load and validate food data and calculate recipe nutrition."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

from .nutrition import NUTRIENTS


CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.mock.json"


@dataclass(frozen=True)
class Catalog:
    source: str
    items: dict[str, dict]


def _is_positive_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _index_entries(entries: list[dict], existing: dict[str, dict]) -> dict[str, dict]:
    indexed = {}
    for entry in entries:
        food_id = entry.get("id")
        name = entry.get("name")
        if not isinstance(food_id, str) or not food_id.strip() or not isinstance(name, str) or not name.strip():
            raise ValueError("Каждой позиции справочника нужны ID и название.")
        if food_id in indexed or food_id in existing:
            raise ValueError(f"Повторяющийся ID справочника: {food_id}.")
        indexed[food_id] = entry
    return indexed


def read_catalog(path: Path = CATALOG_PATH) -> Catalog:
    data = json.loads(path.read_text(encoding="utf-8"))
    source = data.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Укажи источник данных справочника.")
    foods = _index_entries(data["foods"], {})
    recipes = _index_entries(data["recipes"], foods)

    for food_id, food in foods.items():
        nutrients = food.get("per_100g")
        if not _is_positive_number(food.get("portion_g")):
            raise ValueError(f"Некорректная типовая порция: {food_id}.")
        if not isinstance(nutrients, dict) or nutrients.keys() != set(NUTRIENTS) or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for value in nutrients.values()
        ):
            raise ValueError(f"Некорректные КБЖУ на 100 г: {food_id}.")

    items = foods.copy()
    for recipe_id, recipe in recipes.items():
        ingredients = recipe.get("ingredients_g")
        if not isinstance(ingredients, dict) or not ingredients or any(
            food_id not in foods or not _is_positive_number(grams)
            for food_id, grams in ingredients.items()
        ):
            raise ValueError(f"Некорректный состав рецепта: {recipe_id}.")
        portion = sum(ingredients.values())
        items[recipe_id] = {
            **recipe,
            "portion_g": portion,
            "per_100g": {
                nutrient: sum(
                    foods[food_id]["per_100g"][nutrient] * grams
                    for food_id, grams in ingredients.items()
                ) / portion
                for nutrient in NUTRIENTS
            },
        }
    return Catalog(source=source, items=items)


def load_catalog() -> dict[str, dict]:
    """Return selectable items by ID with nutrition per 100 g."""
    return read_catalog().items

"""Prepare a diary draft from a photo, a nutrition label, or text."""

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from .catalog import read_catalog
from .gemma import request_json
from .nutrition import NUTRIENTS
from .prompts import (
    LABEL_ESTIMATE_PROMPT,
    LABEL_ESTIMATE_SCHEMA,
    LABEL_PROMPT,
    LABEL_SCHEMA,
    PHOTO_MASS_MESSAGE,
    PHOTO_MODEL,
    PHOTO_PROMPT,
    PHOTO_SCHEMA,
    PHOTO_THINKING,
    TEXT_PROMPT,
    TEXT_SCHEMA,
)

IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024
NUMERIC_FIELDS = ("mass_g", *NUTRIENTS)
Prediction = dict[str, str | float | None]


def _validate_number(
    value: object, field: str, *, allow_zero_mass: bool = False, max_value: float | None = None
) -> None:
    if value is None:
        return
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Некорректное числовое поле {field}")
    if field == "mass_g" and value == 0 and not allow_zero_mass:
        raise ValueError("Масса должна быть больше нуля.")
    if max_value is not None and value > max_value:
        raise ValueError(f"Слишком большое значение поля {field}")


def _validate_per_100g(nutrients: object) -> dict[str, float | None] | None:
    if nutrients is None:
        return None
    if not isinstance(nutrients, dict) or nutrients.keys() != set(NUTRIENTS):
        raise ValueError("Некорректные КБЖУ на 100 г.")
    cleaned = {}
    for field in NUTRIENTS:
        value = nutrients[field]
        limit = 900 if field == "calories_kcal" else 100
        _validate_number(value, field, max_value=limit)
        cleaned[field] = value
    return cleaned


@dataclass(frozen=True)
class NutritionBasis:
    mass_g: float | None
    nutrients: dict[str, float | None]


@dataclass(frozen=True)
class MealDraft:
    prediction: Prediction
    source: str | None = None
    bases: tuple[NutritionBasis, ...] = ()
    from_text: bool = False
    notes: tuple[str, ...] = ()
    ingredients: tuple[dict, ...] = ()

    def corrected(self, changes: Prediction) -> "MealDraft":
        """Apply manual changes and recalculate nutrients when mass or product changes."""
        data = validate_prediction({**self.prediction, **changes}, allow_unnamed=True)
        source, bases = self.source, self.bases
        product = data["product"]
        previous_name = self.prediction["product"]
        name_changed = (product or "").casefold() != (previous_name or "").casefold()
        reference_changed = self.from_text and name_changed

        if reference_changed:
            catalog = read_catalog()
            item = next(
                (item for item in catalog.items.values() if product and item["name"].casefold() == product.casefold()),
                None,
            )
            if item is not None:
                source, bases = _catalog_reference(item, catalog.source)
            elif (self.source or "").startswith("Справочник"):
                source, bases = None, ()

        if reference_changed or (data["mass_g"] != self.prediction["mass_g"] and bases):
            mass = data["mass_g"]
            basis = _pick_basis(bases, mass)
            for field in NUTRIENTS:
                if basis is not None and mass is not None and basis.mass_g is not None and basis.nutrients[field] is not None:
                    data[field] = round(basis.nutrients[field] * mass / basis.mass_g, 3)
                else:
                    data[field] = None
            for field in NUTRIENTS:
                if field in changes:
                    data[field] = changes[field]

        return replace(self, prediction=validate_prediction(data, allow_unnamed=True), source=source, bases=bases)


def _pick_basis(bases: tuple[NutritionBasis, ...], mass: float | None) -> NutritionBasis | None:
    if not bases:
        return None
    if mass is not None:
        exact = next((b for b in bases if b.mass_g == mass), None)
        if exact is not None:
            return exact
    return next((b for b in bases if b.mass_g is not None), None)


@dataclass(frozen=True)
class FoodLabel:
    product: str | None
    per_100g: NutritionBasis | None
    per_serving: NutritionBasis | None

    @property
    def bases(self) -> tuple[NutritionBasis, ...]:
        return tuple(
            column for column in (self.per_100g, self.per_serving)
            if column and column.mass_g and any(v is not None for v in column.nutrients.values())
        )

    def draft(self, consumed_g: float | None = None) -> MealDraft:
        prediction = dict.fromkeys(NUMERIC_FIELDS) | {"product": self.product}
        return MealDraft(prediction, "Этикетка", self.bases).corrected({"mass_g": consumed_g})


def draft_from_label(
    label: FoodLabel, consumed_g: float | None = None,
) -> tuple[MealDraft, dict[str, float] | None, dict[str, float | None] | None]:
    """Preserve readable label values and estimate missing nutrients from the product name.

    Returns the diary draft, an optional pure estimate per 100 g, and the per-100 g
    basis used to recalculate the draft when the consumed mass changes.
    """
    effective_mass = consumed_g if consumed_g is not None else (label.per_serving.mass_g if label.per_serving else None)
    basis = _pick_basis(label.bases, effective_mass)
    basis_mass = basis.mass_g if basis and basis.mass_g else 100.0
    known = basis.nutrients if basis else dict.fromkeys(NUTRIENTS)
    missing = [field for field in NUTRIENTS if known.get(field) is None]
    if not missing or not label.product:
        calculation = None
        if basis and basis.mass_g:
            calculation = {"mass_g": 100.0, **{
                field: (basis.nutrients[field] * 100 / basis.mass_g if basis.nutrients[field] is not None else None)
                for field in NUTRIENTS
            }}
        return label.draft(effective_mass), None, calculation

    estimate: dict[str, float] | None = None
    try:
        raw = request_json(
            LABEL_ESTIMATE_PROMPT + "\n\nНазвание продукта: " + json.dumps(label.product, ensure_ascii=False),
            operation="label_estimation",
            max_tokens=256,
            response_schema=LABEL_ESTIMATE_SCHEMA,
        )
        estimate = _validate_per_100g(raw)
        if estimate is None or any(estimate[field] is None for field in NUTRIENTS):
            raise ValueError("В оценке отсутствуют значения КБЖУ.")
    except (RuntimeError, ValueError):
        estimate = None

    if estimate is None:
        fallback = label.draft(effective_mass)
        note = "Проверь рассчитанные значения КБЖУ перед сохранением."
        return replace(fallback, notes=(*fallback.notes, note)), None, None

    combined = {
        field: known[field] if known.get(field) is not None else estimate[field] * basis_mass / 100
        for field in NUTRIENTS
    }
    calculation_per_100g = {"mass_g": 100.0, **{
        field: combined[field] * 100 / basis_mass for field in NUTRIENTS
    }}
    prediction = {"product": label.product, "mass_g": effective_mass}
    for field in NUTRIENTS:
        value = combined[field]
        prediction[field] = round(value * effective_mass / basis_mass, 3) if effective_mass is not None else None
    note = "Проверь рассчитанные значения КБЖУ перед сохранением."
    draft = MealDraft(
        prediction,
        "Этикетка с приблизительной оценкой",
        (NutritionBasis(basis_mass, combined),),
        notes=(note,),
    )
    return draft, estimate, calculation_per_100g


def validate_prediction(result: object, *, allow_unnamed: bool = False) -> Prediction:
    """Validate the shared prediction format and return a normalized copy."""
    if not isinstance(result, dict) or result.keys() != {"product", *NUMERIC_FIELDS}:
        raise ValueError("Неожиданный набор полей")

    cleaned = result.copy()
    product = cleaned["product"]
    if product is not None:
        if not isinstance(product, str) or not product.strip():
            raise ValueError("Некорректное название продукта")
        cleaned["product"] = product.strip()

    for field in NUMERIC_FIELDS:
        value = cleaned[field]
        _validate_number(value, field)
        if value is not None and cleaned["product"] is None and not allow_unnamed:
            raise ValueError(f"Некорректная оценка {field}")
    return cleaned


def _load_image(image_path: str | Path) -> tuple[str, bytes]:
    path = Path(image_path).expanduser()
    image_type = IMAGE_TYPES.get(path.suffix.lower())
    if image_type is None:
        raise ValueError("Нужен файл JPEG или PNG.")
    if not path.is_file():
        raise ValueError("Файл изображения не найден.")
    size = path.stat().st_size
    if size == 0:
        raise ValueError("Файл изображения пуст.")
    if size > MAX_IMAGE_BYTES:
        raise ValueError(f"Файл изображения слишком большой (максимум {MAX_IMAGE_BYTES // (1024 * 1024)} МБ).")
    return image_type, path.read_bytes()


def _parse_ingredients(ingredients: list) -> tuple[list[dict], list[str], list[str]]:
    parsed, visible, assumed = [], [], []
    for item in ingredients:
        if not isinstance(item, dict) or item.keys() != {"name", "evidence", *NUMERIC_FIELDS}:
            raise ValueError("Некорректный ингредиент.")
        name = item["name"]
        if not isinstance(name, str) or not name.strip() or item["evidence"] not in ("visible", "assumed"):
            raise ValueError("Некорректное название или основание оценки ингредиента.")
        for field in NUMERIC_FIELDS:
            _validate_number(item[field], field, allow_zero_mass=True)
        names = visible if item["evidence"] == "visible" else assumed
        names.append(name.strip())
        parsed.append({**item, "name": name.strip()})
    return parsed, visible, assumed


def _ingredient_totals(ingredients: list[dict]) -> Prediction:
    """Sum only known values. A completely missing nutrient stays unknown."""
    prediction = dict.fromkeys((*NUMERIC_FIELDS, "product"))
    for field in NUMERIC_FIELDS:
        values = [item[field] for item in ingredients if item[field] is not None]
        if values:
            prediction[field] = round(sum(values), 3) if field != "mass_g" else sum(values)
    if prediction["mass_g"] == 0:
        prediction["mass_g"] = None

    return prediction


def _apply_measured_mass(prediction: Prediction, ingredients: list[dict], mass_g: float) -> str | None:
    """Scale the dish and its components together, returning a note for the diary."""
    component_mass = prediction["mass_g"]
    prediction["mass_g"] = mass_g
    if component_mass is None:
        prediction.update(dict.fromkeys(NUTRIENTS))
        return "Не удалось распределить указанную массу между компонентами."
    if component_mass == mass_g:
        return None

    scale = mass_g / component_mass
    for field in NUTRIENTS:
        if prediction[field] is not None:
            prediction[field] = round(prediction[field] * scale, 3)
    for item in ingredients:
        for field in NUMERIC_FIELDS:
            if item[field] is not None:
                item[field] = round(item[field] * scale, 3)
    if abs(component_mass - mass_g) > 1:
        return "КБЖУ пересчитаны на указанную массу порции."
    return None


def estimate_photo(image_path: str | Path, *, mass_g: float | None = None) -> MealDraft:
    """Estimate a dish from a photo, optionally given its measured mass."""
    _validate_number(mass_g, "mass_g")
    image = _load_image(image_path)

    message = PHOTO_MASS_MESSAGE.format(mass_g=mass_g) if mass_g is not None else None
    source = "Фото и указанная масса" if mass_g is not None else "Оценка по фото"

    result = request_json(
        message,
        operation="photo_recognition",
        image=image,
        model=PHOTO_MODEL,
        system_instruction=PHOTO_PROMPT,
        response_schema=PHOTO_SCHEMA,
        thinking_level=PHOTO_THINKING,
    )
    try:
        if not isinstance(result, dict) or result.keys() - {"dish_name"} != {
            "status",
            "ingredients",
            "total",
            "uncertainties",
        }:
            raise ValueError("Некорректный формат ответа.")
        dish_name = result.get("dish_name")
        if dish_name is not None and (not isinstance(dish_name, str) or not dish_name.strip()):
            raise ValueError("Некорректное название блюда.")
        notes = result["uncertainties"]
        if not isinstance(notes, list) or any(not isinstance(note, str) for note in notes):
            raise ValueError("Некорректное описание неопределенности.")

        ingredients = result["ingredients"]
        if result["status"] == "cannot_estimate" and ingredients == [] and result["total"] is None:
            return MealDraft(_ingredient_totals([]), source, notes=tuple(notes))
        if result["status"] != "estimated" or not isinstance(ingredients, list) or not ingredients:
            raise ValueError("Для оценки нужен список ингредиентов.")

        parsed_ingredients, visible, assumed = _parse_ingredients(ingredients)
        prediction = _ingredient_totals(parsed_ingredients)
        if mass_g is not None:
            note = _apply_measured_mass(prediction, parsed_ingredients, mass_g)
            if note:
                notes = [note, *notes]

        prediction["product"] = (
            dish_name.strip() if dish_name else ", ".join(dict.fromkeys(visible or assumed))
        )
        if assumed:
            notes = [f"Предполагаемые компоненты · {', '.join(dict.fromkeys(assumed))}", *notes]

        bases = ()
        if prediction["mass_g"] is not None:
            bases = (NutritionBasis(prediction["mass_g"], {field: prediction[field] for field in NUTRIENTS}),)

        return MealDraft(
            validate_prediction(prediction),
            source,
            bases=bases,
            notes=tuple(notes),
            ingredients=tuple(parsed_ingredients),
        )
    except (OverflowError, ValueError) as error:
        raise RuntimeError(f"Не удалось обработать результат оценки. {error}") from error


def predict_food(image_path: str | Path, *, mass_g: float | None = None) -> Prediction:
    """Return the flat food diary prediction for an image."""
    return estimate_photo(image_path, mass_g=mass_g).prediction


def _label_column(column: object, *, serving: bool) -> NutritionBasis | None:
    if column is None:
        return None
    fields = set(NUTRIENTS) | ({"mass_g"} if serving else set())
    if not isinstance(column, dict) or column.keys() != fields:
        raise ValueError("Некорректные поля этикетки.")
    for field, value in column.items():
        _validate_number(value, field)
    return NutritionBasis(column["mass_g"] if serving else 100, {field: column[field] for field in NUTRIENTS})


def read_label(image_path: str | Path) -> FoodLabel:
    """Read labeled nutrition columns, preserving their original serving basis."""
    result = request_json(LABEL_PROMPT, operation="label_reading", image=_load_image(image_path), max_tokens=768, response_schema=LABEL_SCHEMA)
    try:
        if not isinstance(result, dict) or result.keys() != {"product", "per_100g", "per_serving"}:
            raise ValueError("Некорректный формат этикетки.")
        product = validate_prediction(dict.fromkeys(NUMERIC_FIELDS) | {"product": result["product"]})["product"]
        return FoodLabel(
            product=product,
            per_100g=_label_column(result["per_100g"], serving=False),
            per_serving=_label_column(result["per_serving"], serving=True),
        )
    except (OverflowError, ValueError) as error:
        raise RuntimeError(f"Не удалось прочитать этикетку. {error}") from error


def _catalog_reference(item: dict | None, source: str) -> tuple[str | None, tuple[NutritionBasis, ...]]:
    if item is None:
        return None, ()
    return f"Справочник ({source}) · {item['name']}", (NutritionBasis(100, item["per_100g"]),)


def describe_meal(description: str) -> MealDraft:
    """Extract the named dish and explicit mass, using catalog or model nutrition."""
    if not description.strip():
        raise ValueError("Введи описание блюда.")
    catalog = read_catalog()
    query = {"description": description, "catalog": {key: item["name"] for key, item in catalog.items.items()}}
    result = request_json(
        TEXT_PROMPT + json.dumps(query, ensure_ascii=False),
        operation="text_recognition",
        max_tokens=512,
        response_schema=TEXT_SCHEMA,
    )
    try:
        if not isinstance(result, dict) or result.keys() - {"per_100g"} != {"product", "mass_g", "catalog_id"}:
            raise ValueError("Некорректный формат описания.")
        food_id = result["catalog_id"]
        if food_id is not None and (not isinstance(food_id, str) or food_id not in catalog.items):
            raise ValueError("Выбран ID вне справочника.")
        product = result["product"]
        if isinstance(product, str) and product.strip():
            cleaned = product.strip()
            product = cleaned[0].upper() + cleaned[1:]
        prediction = dict.fromkeys(NUMERIC_FIELDS) | {"product": product}
        if product is None and (food_id is not None or result["mass_g"] is not None):
            raise ValueError("Для массы или позиции справочника нужно название блюда.")

        notes: tuple[str, ...] = ()
        if food_id is not None:
            source, bases = _catalog_reference(catalog.items[food_id], catalog.source)
        else:
            estimated = _validate_per_100g(result.get("per_100g"))
            if estimated is not None and prediction["product"] is not None:
                source = "Приблизительная оценка"
                bases = (NutritionBasis(100, estimated),)
                notes = ("Блюда нет в справочнике, КБЖУ оценены приблизительно.",)
            else:
                source, bases = None, ()

        draft = MealDraft(prediction, source, bases, from_text=True, notes=notes)
        return draft.corrected({"mass_g": result["mass_g"]})
    except (OverflowError, ValueError) as error:
        raise RuntimeError(f"Не удалось разобрать описание. {error}") from error

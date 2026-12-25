"""Approximate edible weights for individual products, in grams."""

from dataclasses import dataclass, replace
import re

from .catalog import read_catalog
from .recognition import ESTIMATED_MASS_NOTE, MealDraft, NutritionBasis, _empty_prediction


@dataclass(frozen=True)
class Measure:
    label: str
    grams: float


PIECE = "штука"
CUP = "чашка"
TABLE = "столовая ложка"
TEA = "чайная ложка"
# Household estimates for a medium item, a 250 ml cup or a level spoon.
MEASURES = {
    "apple": {PIECE: 150},
    "banana": {PIECE: 120},
    "pear": {PIECE: 160},
    "orange": {PIECE: 130},
    "egg": {PIECE: 50},
    "tomato": {PIECE: 120},
    "cucumber": {PIECE: 100},
    "milk": {CUP: 250, TABLE: 15, TEA: 5},
    "kefir": {CUP: 250, TABLE: 15, TEA: 5},
    "yogurt": {CUP: 250, TABLE: 15, TEA: 5},
    "rice": {CUP: 180, TABLE: 20},
    "buckwheat": {CUP: 170, TABLE: 20},
    "oil": {TABLE: 14, TEA: 5},
    "peanut_butter": {TABLE: 16, TEA: 5},
    "cottage_cheese": {TABLE: 20, TEA: 7},
}
APPLE_SIZES = {"маленькое": 100, "среднее": 150, "большое": 200}
ALIASES = {
    "apple": r"яблок[оаи]|яблок",
    "banana": r"банан(?:а|ов)?",
    "pear": r"груш[аиу]?",
    "orange": r"апельсин(?:а|ов)?",
    "egg": r"яйц[оа]|яиц|варен(?:ое яйцо|ых яиц|ые яйца)",
    "tomato": r"помидор(?:а|ов)?",
    "cucumber": r"огурец|огурц(?:а|ов)",
    "milk": r"молок[оа](?: 2[.,]5 ?%)?",
    "kefir": r"кефир[а]?(?: 2[.,]5 ?%)?",
    "yogurt": r"(?:натурального )?йогурт[а]?",
    "rice": r"(?:вареного|отварного) риса|рис отварной",
    "buckwheat": r"(?:вареной|отварной) гречки|гречка отварная",
    "oil": r"оливков(?:ое масло|ого масла)",
    "cottage_cheese": r"творог[а]?(?: 5 ?%)?",
    "peanut_butter": r"арахисов(?:ая паста|ой пасты)",
}
UNITS = {
    PIECE: r"шт\.?|штук[аиу]?",
    CUP: r"чаш(?:ка|ки|ек|ку)",
    TABLE: r"ст(?:олов(?:ая|ые|ых|ую|ой) лож(?:ка|ки|ек|ку)|\.? ?л\.?)",
    TEA: r"ч(?:айн(?:ая|ые|ых|ую|ой) лож(?:ка|ки|ек|ку)|\.? ?л\.?)",
}


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("ё", "е").split()).rstrip(".")


def product_id(name: str) -> str | None:
    name = normalize(name)
    for key, pattern in ALIASES.items():
        if re.fullmatch(pattern, name):
            return key
    for key, item in read_catalog().items.items():
        if key in MEASURES and normalize(item["name"]) == name:
            return key
    return None


def measures_for(name: str) -> dict[str, int]:
    return MEASURES.get(product_id(name), {})


def estimate(text: str, product: str | None = None) -> tuple[str, Measure] | None:
    """Resolve only an unambiguous single product. Never apply a unit to a mixed dish."""
    text = normalize(text)
    match = re.fullmatch(r"(?:(\d+(?:[.,]\d+)?|пол|половина|1/2) *)?(.+)", text)
    if not match:
        return None
    amount, rest = match.groups()
    count = 0.5 if amount in ("пол", "половина", "1/2") else float((amount or "1").replace(",", "."))
    unit = PIECE
    for label, pattern in UNITS.items():
        parsed = re.fullmatch(rf"(?:{pattern})(?: (.+))?", rest)
        if parsed:
            unit, rest = label, parsed.group(1) or ""
            break
    else:
        if not amount:
            return None
    key = product_id(rest or product or "")
    if key is None or unit not in MEASURES[key]:
        return None
    if product is not None and key != product_id(product):
        return None
    if not 0 < count <= 100:
        raise ValueError("Укажи количество больше нуля и до 100.")
    grams = MEASURES[key][unit]
    return key, Measure(f"{count:g} × {unit} по {grams} г", count * grams)


def package_mass(text: str) -> float | None:
    match = re.fullmatch(
        r"(половина|пол|четверть|1/2|1/4|3/4|вся) *упаковк[иа] *(\d+(?:[.,]\d+)?) *г",
        normalize(text),
    )
    if not match:
        return None
    fraction, weight = match.groups()
    factor = {"половина": .5, "пол": .5, "четверть": .25, "1/2": .5, "1/4": .25, "3/4": .75, "вся": 1}
    return factor[fraction] * float(weight.replace(",", "."))


def weight_arguments(text: str, product: str) -> dict | None:
    mass = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(г|гр|грамм(?:а|ов)?|кг)\.?", text.lower())
    if mass:
        grams = float(mass[1].replace(",", "."))
        return {"grams": grams * 1000 if mass[2] == "кг" else grams}
    grams = package_mass(text)
    if grams is not None:
        return {"grams": grams}
    portion = estimate(text, product)
    if portion:
        measure = portion[1]
        return {"grams": measure.grams, "measure": measure.label}
    return None


def household_meal(text: str) -> MealDraft | None:
    result = estimate(text)
    if not result:
        return None
    key, measure = result
    item = read_catalog().items[key]
    basis = NutritionBasis(100, item["per_100g"])
    draft = MealDraft(_empty_prediction(item["name"]), "Справочник", (basis,), from_text=True)
    return replace(draft.corrected({"mass_g": measure.grams}), notes=(ESTIMATED_MASS_NOTE, measure.label))

"""Agent tools prepare results and drafts without changing the diary."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast
from uuid import uuid4

from .drafts import Draft, restore_meal
from .history import get_daily_summary, get_plans, get_profile, get_saved_targets
from .nutrition import Activity, Goal, Questionnaire, Sex, daily_targets
from .planning import merge_exclusions, plan_week_from_targets
from .recognition import describe_meal, draft_from_label, estimate_photo, read_label
from .references import list_workout_activities, lookup_guidelines
from .workouts import build_workout_entry


@dataclass(frozen=True)
class ToolContext:
    user_id: str
    db_path: str | Path
    image_path: str | Path | None
    image_kind: str | None
    grams: float | None


ToolResult = tuple[dict, Draft | None]


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _preference(raw: object, saved: str) -> str:
    """A missing field keeps the saved value. A dash explicitly clears it."""
    if raw is None:
        return saved
    if not isinstance(raw, str):
        raise ValueError("Укажи предпочтения и исключения текстом.")
    text = raw.strip()
    return "" if text == "-" else text


def _compact_week_preview(plan: dict) -> dict:
    days = []
    for day in plan.get("days", []):
        meals = {
            meal: [f"{item['name']} ({round(item['mass_g'])} г)" for item in items]
            for meal, items in day.get("meals", {}).items()
        }
        days.append({"weekday": day.get("weekday"), "meals": meals, "totals": day.get("totals")})
    return {
        "daily_targets": plan.get("daily_targets"),
        "days": days,
        "excluded_foods": plan.get("excluded_foods"),
        "excluded_notes": plan.get("excluded_notes"),
    }


def _get_user_state(ctx: ToolContext) -> ToolResult:
    profile = get_profile(ctx.user_id, db_path=ctx.db_path)
    summary = get_daily_summary(ctx.user_id, db_path=ctx.db_path)
    plans = get_plans(ctx.user_id, db_path=ctx.db_path)
    week_plans = [
        {
            "plan_id": p["plan_id"],
            "created_at": p["created_at"],
            "daily_targets": p["payload"].get("daily_targets"),
        }
        for p in plans
        if p["kind"] == "week"
    ][:3]
    return {
        "profile": asdict(profile) if profile else None,
        "today": summary,
        "saved_week_plans": week_plans,
    }, None


def _preview_meal(args: dict, ctx: ToolContext) -> ToolResult:
    kind = ctx.image_kind or str(args.get("kind") or "text").strip()
    if kind not in {"text", "photo", "label"}:
        raise ValueError("kind должен быть text, photo или label.")
    grams = ctx.grams if ctx.grams is not None else args.get("grams")
    if grams is not None:
        if not _is_finite_number(grams) or grams <= 0:
            raise ValueError("grams должен быть положительным числом.")
        grams = float(grams)

    estimated_nutrients = None
    if kind == "text":
        description = str(args.get("description") or "").strip()
        if not description:
            raise ValueError("Нужно описание блюда (description).")
        draft = describe_meal(description)
        if grams is not None:
            draft = draft.corrected({"mass_g": grams})
    else:
        if ctx.image_path is None:
            raise ValueError("Изображение не приложено. Попроси пользователя загрузить фото.")
        if kind == "photo":
            draft = estimate_photo(ctx.image_path, mass_g=grams)
        else:
            label = read_label(ctx.image_path)
            draft, estimated_nutrients, _ = draft_from_label(label, grams)
    notes = list(draft.notes)
    if estimated_nutrients:
        notes.append("Часть значений оценена приблизительно по названию продукта.")

    if not draft.prediction.get("product"):
        raise ValueError("Не удалось распознать блюдо. Уточни название.")
    if draft.prediction["calories_kcal"] is None and not any(
        basis.nutrients["calories_kcal"] is not None for basis in draft.bases
    ):
        raise ValueError("Недостаточно данных для расчета КБЖУ. Уточни состав блюда.")
    pending: Draft = {
        "kind": "meal",
        "payload": draft.prediction,
        "notes": notes,
        "source": draft.source,
        "bases": [asdict(basis) for basis in draft.bases],
        "from_text": draft.from_text,
    }
    return {
        "draft_created": True,
        "pending_kind": "meal",
        "prediction": draft.prediction,
        "source": draft.source,
        "notes": notes,
    }, pending


def _calculate_targets(args: dict, ctx: ToolContext) -> ToolResult:
    required = ("age_years", "sex", "height_cm", "weight_kg", "goal", "activity")
    missing = [field for field in required if args.get(field) is None]
    if missing:
        raise ValueError(f"Не хватает обязательных параметров анкеты: {', '.join(missing)}.")
    age = args["age_years"]
    if type(age) is not int:
        raise ValueError("age_years должен быть целым числом.")
    height, weight = args["height_cm"], args["weight_kg"]
    if not _is_finite_number(height) or not _is_finite_number(weight):
        raise ValueError("height_cm и weight_kg должны быть конечными числами.")

    existing = get_profile(ctx.user_id, db_path=ctx.db_path)
    preferences = args.get("food_preferences")
    exclusions = args.get("food_exclusions")
    answers = Questionnaire(
        age_years=age,
        sex=cast(Sex, str(args["sex"])),
        height_cm=float(height),
        weight_kg=float(weight),
        goal=cast(Goal, str(args["goal"])),
        activity=cast(Activity, str(args["activity"])),
        food_preferences=_preference(preferences, existing.food_preferences if existing else ""),
        food_exclusions=_preference(exclusions, existing.food_exclusions if existing else ""),
    )
    targets = daily_targets(answers)
    profile = asdict(answers)
    # Catalog IDs belong to the standalone planner, not the saved questionnaire.
    del profile["preferred_food_ids"], profile["excluded_food_ids"]
    pending: Draft = {
        "kind": "targets",
        "payload": {
            "profile": profile,
            "daily_targets": targets,
            "prefs_provided": preferences is not None,
            "excl_provided": exclusions is not None,
        },
        "notes": ["Расчет по формуле Миффлина–Сан Жеора (справочный ориентир)."],
    }
    return {
        "draft_created": True,
        "pending_kind": "targets",
        "daily_targets": targets,
        "profile": profile,
    }, pending


def _draft_week_plan(args: dict, ctx: ToolContext) -> ToolResult:
    targets = get_saved_targets(ctx.user_id, db_path=ctx.db_path)
    if targets is None:
        raise ValueError("Цели КБЖУ еще не сохранены. Сначала заполни анкету и сохрани цели.")
    profile = get_profile(ctx.user_id, db_path=ctx.db_path)
    raw_prefs, raw_excl = args.get("food_preferences"), args.get("food_exclusions")
    prefs = _preference(raw_prefs, profile.food_preferences if profile else "")
    excl = merge_exclusions(profile.food_exclusions if profile else "", raw_excl or "")
    plan = plan_week_from_targets(targets, food_preferences=prefs, food_exclusions=excl)
    pending: Draft = {
        "kind": "week_plan",
        "payload": {**plan, "food_preferences": prefs, "food_exclusions": excl},
        "notes": ["Черновик меню на 7 дней. Сохранится после подтверждения."],
    }
    return {"draft_created": True, "pending_kind": "week_plan", "plan": _compact_week_preview(plan)}, pending


def _draft_workout(args: dict, ctx: ToolContext) -> ToolResult:
    profile = get_profile(ctx.user_id, db_path=ctx.db_path)
    if profile is None:
        raise ValueError(
            "Профиль не заполнен. Сначала сохрани анкету с весом, чтобы рассчитать расход калорий."
        )
    activity_id = str(args.get("activity_id") or "").strip()
    duration = args.get("duration_min")
    if not _is_finite_number(duration):
        raise ValueError("Укажи длительность тренировки в минутах (duration_min).")
    workout = build_workout_entry(
        activity_id, float(duration), profile.weight_kg, description=args.get("description", "")
    )
    pending: Draft = {
        "kind": "workout",
        "payload": workout,
        "notes": [f"Примерный расход рассчитан по весу из профиля ({profile.weight_kg:g} кг)."],
    }
    return {"draft_created": True, "pending_kind": "workout", "workout": workout}, pending


DRAFT_TOOLS = {
    "preview_meal": _preview_meal,
    "calculate_targets": _calculate_targets,
    "draft_week_plan": _draft_week_plan,
    "draft_workout": _draft_workout,
}


def execute_tool(name: str, args: dict, ctx: ToolContext, pending: Draft | None) -> ToolResult:
    if name == "get_user_state":
        return _get_user_state(ctx)
    if name == "lookup_guidelines":
        return {"guidelines": lookup_guidelines(str(args.get("topic") or "").strip())}, None
    if name == "list_workout_activities":
        return {"activities": list_workout_activities()}, None
    if name == "update_meal_mass":
        if not pending or pending["kind"] != "meal":
            raise ValueError("Нет черновика блюда для изменения массы.")
        grams = args.get("grams")
        if not _is_finite_number(grams) or grams <= 0:
            raise ValueError("Укажи положительную массу в граммах.")
        meal = restore_meal(pending).corrected({"mass_g": grams})
        updated: Draft = {**pending, "payload": meal.prediction, "draft_id": uuid4().hex}
        return {"prediction": meal.prediction}, updated
    if name not in DRAFT_TOOLS:
        raise ValueError(f"Инструмент '{name}' не разрешен.")
    if pending:
        return {
            "code": "pending_draft",
            "error": "Сначала подтверди или отмени текущий черновик.",
        }, None
    result, draft = DRAFT_TOOLS[name](args, ctx)
    if draft:
        draft["draft_id"] = uuid4().hex
    return result, draft

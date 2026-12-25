"""Agent tools prepare results and drafts without changing the diary."""

from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import cast
from uuid import uuid4

from .drafts import Draft, entry_change, preference_change, rescale_workout, restore_meal
from .history import (
    diary_entry, get_daily_summary, get_period_stats, get_plans, get_profile, get_saved_targets,
    get_weight_history, parse_entry_date, weight_on_day,
)
from .nutrition import Activity, Goal, NUTRIENTS, Questionnaire, Sex, daily_targets, is_finite_number
from .planning import merge_exclusions, plan_week_from_targets
from .portions import household_meal
from .recognition import (
    ESTIMATED_MASS_NOTE,
    FoodLabel,
    LabelDetected,
    MealDraft,
    NutritionBasis,
    describe_meal,
    estimate_photo,
    read_label,
    revise_meal,
    without_ingredient,
)
from .records import PendingMeal, WeekPlan
from .references import list_workout_activities, lookup_guidelines
from .workouts import build_workout_entry


@dataclass(frozen=True)
class ToolContext:
    user_id: str
    db_path: str | Path
    image_path: str | Path | None
    image_kind: str | None
    grams: float | None
    from_profile_form: bool = False


ToolResult = tuple[dict, Draft | None]


class DuplicatePositionError(ValueError):
    """An extra meal is already present in the active portion or its queue."""


def _preference(raw: object, saved: str) -> str:
    """A missing field keeps the saved value. A dash explicitly clears it."""
    if raw is None:
        return saved
    if not isinstance(raw, str):
        raise ValueError("Укажи предпочтения и исключения текстом.")
    text = raw.strip()
    return "" if text == "-" else text


def _compact_week_preview(plan: WeekPlan) -> dict:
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
            "plan_id": plan["plan_id"],
            "created_at": plan["created_at"],
            "daily_targets": plan["payload"].get("daily_targets"),
        }
        for plan in plans
        if plan["kind"] == "week"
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
        if not is_finite_number(grams) or grams <= 0:
            raise ValueError("grams должен быть положительным числом.")
        grams = float(grams)

    if kind == "text":
        description = str(args.get("description") or "").strip()
        if not description:
            raise ValueError("Нужно описание блюда (description).")
        draft = (household_meal(description) or describe_meal(description)).with_portion_mass(grams)
    elif ctx.image_path is None:
        raise ValueError("Изображение не приложено. Попроси пользователя загрузить фото.")
    else:
        note = str(args.get("description") or "").strip()
        extra = {"note": note} if note else {}
        if kind == "photo":
            try:
                draft = estimate_photo(ctx.image_path, mass_g=grams, detect_label=True, **extra)
            except LabelDetected:
                kind = "label"
        if kind == "label":
            try:
                label = read_label(ctx.image_path, **extra)
            except RuntimeError:
                # The user can still transcribe the package without a second upload.
                label = FoodLabel(None, None, None)
            draft = label.portion(grams)

    pending = _meal_action(draft, is_label=kind == "label")
    if kind == "label":
        pending["label_columns"] = asdict(label)
    if draft.additional:
        pending["queue"] = [_meal_action(item) for item in draft.additional]
    return {
        "draft_created": True,
        "pending_kind": "meal",
        "prediction": draft.prediction,
        "source": draft.source,
        "notes": pending["notes"],
    }, pending


def _meal_action(draft: MealDraft, *, is_label: bool = False) -> PendingMeal:
    if not is_label:
        _require_recognized_meal(draft)
    return {
        "draft_id": uuid4().hex,
        "kind": "meal",
        "is_label": is_label,
        "payload": draft.prediction,
        "notes": list(draft.notes),
        "ingredients": list(draft.ingredients),
        "source": draft.source,
        "bases": [asdict(basis) for basis in draft.bases],
        "from_text": draft.from_text,
        "mass_estimated": ESTIMATED_MASS_NOTE in draft.notes or draft.source == "Оценка по фото",
        "confidence": draft.confidence,
        "alternative": draft.alternative,
    }


def _require_recognized_meal(draft: MealDraft) -> None:
    if not draft.prediction.get("product"):
        raise ValueError("Не удалось распознать блюдо. Уточни название.")
    if draft.prediction["calories_kcal"] is None and not any(
        basis.nutrients["calories_kcal"] is not None for basis in draft.bases
    ):
        raise ValueError("Недостаточно данных для расчета КБЖУ. Уточни состав блюда.")


def _replace_pending(pending: Draft, updated: Draft) -> Draft:
    """Keep the draft queue and always assign a fresh ID when revising the active draft."""
    result = updated.copy()
    result["draft_id"] = uuid4().hex
    if pending.get("queue") and "queue" not in updated:
        result["queue"] = pending["queue"]
    return result


def _correct_label(args: dict, pending: PendingMeal) -> PendingMeal:
    meal = restore_meal(pending)
    grams = args.get("grams")
    effective_grams = grams if grams is not None else meal.prediction["mass_g"]
    product = args.get("product") or meal.prediction["product"]
    if args.get("values") is not None:
        if not isinstance(args["values"], str):
            raise ValueError("Укажи четыре числа с упаковки на 100 г.")
        values = args["values"].split()
        columns = pending.get("label_columns", {})
        per_100g = columns.get("per_100g")
        if per_100g and len(values) == 1:
            nutrients = per_100g["nutrients"]
            missing = [key for key in NUTRIENTS if nutrients[key] is None]
            if len(missing) == 1:
                values = [values[0] if key == missing[0] else str(nutrients[key]) for key in NUTRIENTS]
        label = FoodLabel.from_values(product, " ".join(values))
        serving = NutritionBasis(**columns["per_serving"]) if columns.get("per_serving") else None
        meal = FoodLabel(product, label.per_100g, serving).draft(effective_grams)
    else:
        if not product and grams is None:
            raise ValueError("Напиши название продукта.")
        changes: dict[str, str | float | None] = {}
        if args.get("product"):
            changes["product"] = args["product"]
        if grams is not None:
            changes["mass_g"] = grams
        if not changes:
            raise ValueError("Укажи название, массу или значения на 100 г.")
        meal = meal.corrected(changes)
    updated = _meal_action(meal, is_label=True)
    columns = pending.get("label_columns", {}).copy()
    columns["product"] = meal.prediction["product"]
    if args.get("values") is not None:
        columns["per_100g"] = asdict(label.per_100g)
    updated["label_columns"] = columns
    return cast(PendingMeal, _replace_pending(pending, updated))


def _refresh_label(ctx: ToolContext, pending: PendingMeal) -> PendingMeal:
    if ctx.image_path is None:
        raise ValueError("Пришли фото таблицы КБЖУ.")
    label = read_label(ctx.image_path)
    old = pending["payload"]
    if not label.bases:
        raise ValueError("Таблица не читается. Пришли фото крупнее или введи цифры вручную.")
    if old["product"] and label.product and label.product.casefold() != old["product"].casefold():
        raise ValueError("На фото другое название. Проверь упаковку или начни новый черновик.")
    columns = pending.get("label_columns", {})
    per_100g = label.per_100g or (NutritionBasis(**columns["per_100g"]) if columns.get("per_100g") else None)
    serving = label.per_serving or (NutritionBasis(**columns["per_serving"]) if columns.get("per_serving") else None)
    label = FoodLabel(label.product or old["product"], per_100g, serving)
    updated = _meal_action(label.portion(old["mass_g"]), is_label=True)
    updated["label_columns"] = asdict(label)
    return cast(PendingMeal, _replace_pending(pending, updated))


def _revise_meal(args: dict, pending: PendingMeal) -> PendingMeal:
    note = args.get("description")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("Уточни состав блюда.")
    current = pending["payload"]
    previous = pending.get("revisions", [])
    queue = pending.get("queue", [])
    queued_items = [
        item["payload"]["product"] for item in queue
        if item["kind"] == "meal" and item["payload"]["product"]
    ]
    if args.get("append"):
        # The user explicitly chose a separate position. Keep the active meal intact.
        addition = household_meal(note) or describe_meal(note)
        updated = pending.copy()
        added = [_meal_action(item) for item in (addition, *addition.additional)]
        _check_new_positions(pending, added, queued_items)
        updated["queue"] = [*queue, *added]
        return cast(PendingMeal, _replace_pending(pending, updated))
    if args.get("replace"):
        meal = household_meal(note) or describe_meal(note)
        mass_changed = bool(meal.additional)
    else:
        meal, mass_changed = revise_meal(
            current, pending.get("ingredients", []), note,
            previous_corrections=previous, queued_items=queued_items,
        )
    explicit_grams = args.get("grams")
    if explicit_grams is not None:
        mass = explicit_grams
    elif mass_changed and meal.prediction["mass_g"] is not None:
        mass = meal.prediction["mass_g"]
    else:
        mass = current["mass_g"]
    if mass is not None and (explicit_grams is not None or mass != meal.prediction["mass_g"]):
        meal = meal.corrected({"mass_g": mass})
    updated = _meal_action(meal)
    if meal.additional:
        added = [_meal_action(item) for item in meal.additional]
        _check_new_positions(updated, added, queued_items)
        updated["queue"] = [*added, *queue]
    updated["clarified"] = True
    if not mass_changed:
        updated["mass_estimated"] = pending.get("mass_estimated", False) and explicit_grams is None
    updated["revisions"] = [*previous, note.strip()]
    if (
        explicit_grams is None and not mass_changed
        and ESTIMATED_MASS_NOTE in pending["notes"] and ESTIMATED_MASS_NOTE not in updated["notes"]
    ):
        updated["notes"].append(ESTIMATED_MASS_NOTE)
    return cast(PendingMeal, _replace_pending(pending, updated))


def _check_new_positions(main: PendingMeal, added: list[PendingMeal], queued_items: list[str]) -> None:
    names = [main["payload"]["product"], *queued_items]
    names.extend(item["name"] for item in main.get("ingredients", []))
    included = {name.casefold() for name in names if name}
    for item in added:
        name = item["payload"]["product"]
        if not name:
            raise ValueError("Уточни название дополнительной позиции.")
        if name.casefold() in included:
            raise DuplicatePositionError(f"«{name}» уже есть в составе или очереди. Уточни, что нужно заменить.")
        included.add(name.casefold())


def _update_preferences(args: dict, ctx: ToolContext) -> ToolResult:
    profile = get_profile(ctx.user_id, db_path=ctx.db_path)
    if not profile:
        raise ValueError("Сначала заполни анкету и сохрани цели.")
    preferences = _preference(args.get("food_preferences"), profile.food_preferences)
    if args.get("add_preferences"):
        preferences = merge_exclusions(preferences, args["add_preferences"])
    exclusions = merge_exclusions(profile.food_exclusions, args.get("add_exclusions", ""))
    if args.get("clear_exclusions") is True:
        if args.get("add_exclusions"):
            raise ValueError("Уточни, нужно добавить исключения или очистить список.")
        exclusions = ""
    if (preferences, exclusions) == (profile.food_preferences, profile.food_exclusions):
        raise ValueError("Эти настройки уже сохранены.")
    draft = preference_change(profile, preferences, exclusions)
    return {"draft_created": True, "pending_kind": "preferences"}, draft


def _calculate_targets(args: dict, ctx: ToolContext) -> ToolResult:
    required = ("age_years", "sex", "height_cm", "weight_kg", "goal", "activity")
    missing = [field for field in required if args.get(field) is None]
    if missing:
        raise ValueError(f"Не хватает обязательных параметров анкеты: {', '.join(missing)}.")
    age = args["age_years"]
    if type(age) is not int:
        raise ValueError("age_years должен быть целым числом.")
    height, weight = args["height_cm"], args["weight_kg"]
    if not is_finite_number(height) or not is_finite_number(weight):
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
    if existing and not ctx.from_profile_form and (
        answers.food_preferences != existing.food_preferences
        or answers.food_exclusions != existing.food_exclusions
    ):
        if any(getattr(answers, key) != getattr(existing, key) for key in required):
            raise ValueError("Меняй настройки питания отдельно от анкеты через update_food_preferences.")
        return _update_preferences({
            "food_preferences": preferences,
            "add_exclusions": answers.food_exclusions if exclusions is not None else "",
            "clear_exclusions": exclusions == "-",
        }, ctx)
    targets = daily_targets(answers)
    profile = asdict(answers)
    # Catalog IDs belong to the standalone planner, not the saved questionnaire.
    del profile["preferred_food_ids"], profile["excluded_food_ids"]
    pending: Draft = {
        "kind": "targets",
        "payload": {
            "profile": profile,
            "daily_targets": targets,
            "prefs_provided": (existing is None or ctx.from_profile_form) and preferences is not None,
            "excl_provided": (existing is None or ctx.from_profile_form) and exclusions is not None,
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
    preferences = _preference(args.get("food_preferences"), profile.food_preferences if profile else "")
    if args.get("add_preferences"):
        preferences = merge_exclusions(preferences, args["add_preferences"])
    exclusions = merge_exclusions(profile.food_exclusions if profile else "", args.get("food_exclusions") or "")
    plan = plan_week_from_targets(targets, food_preferences=preferences, food_exclusions=exclusions)
    pending: Draft = {
        "kind": "week_plan",
        "payload": {**plan, "food_preferences": preferences, "food_exclusions": exclusions},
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
    if not is_finite_number(duration):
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


def _change_entry(args: dict, ctx: ToolContext) -> ToolResult:
    if args.get("description"):
        if args.get("kind") != "meal" or args.get("action") != "edit":
            raise ValueError("Состав можно менять только у блюда.")
        before = diary_entry(ctx.user_id, "meal", args["entry_id"], db_path=ctx.db_path)
        current = {key: before[key] for key in ("product", "mass_g", *NUTRIENTS)}
        revised = _revise_meal(
            {"description": args["description"], "grams": args.get("amount")},
            {"kind": "meal", "payload": current, "notes": []},
        )
        if not revised["payload"]["mass_g"] or revised["payload"]["calories_kcal"] is None:
            raise ValueError("Уточни массу и состав блюда.")
        change = {"kind": "meal", "entry_id": args["entry_id"], "before": before,
                  "after": revised["payload"], "bases": revised["bases"]}
        draft = {"kind": "change", "payload": change, "notes": []}
        if revised.get("queue"):
            draft["queue"] = revised["queue"]
        return {"draft_created": True, "pending_kind": "change"}, draft
    draft = entry_change(
        ctx.user_id,
        args["kind"],
        args["entry_id"],
        args["action"],
        args.get("amount"),
        db_path=ctx.db_path,
    )
    return {"draft_created": True, "pending_kind": "change"}, draft


def _log_weight(args: dict, ctx: ToolContext) -> ToolResult:
    value = args.get("weight_kg")
    if not is_finite_number(value) or not 20 <= value <= 400:
        raise ValueError("Укажи вес от 20 до 400 кг.")
    day = parse_entry_date(args.get("date"))
    data = {"entry_date": day, "weight_kg": round(value, 2),
            "before": weight_on_day(ctx.user_id, day, db_path=ctx.db_path)}
    return {"draft_created": True, "pending_kind": "weight"}, {"kind": "weight", "payload": data, "notes": []}


def _update_profile(args: dict, ctx: ToolContext) -> ToolResult:
    profile = get_profile(ctx.user_id, db_path=ctx.db_path)
    if not profile:
        raise ValueError("Сначала заполни профиль.")
    fields = ("age_years", "sex", "height_cm", "weight_kg", "goal", "activity")
    if not args or args.keys() - set(fields):
        raise ValueError("Уточни, какой параметр профиля изменить.")
    return _calculate_targets({key: args.get(key, getattr(profile, key)) for key in fields}, ctx)


READ_TOOLS = {"get_user_state", "lookup_guidelines", "list_workout_activities",
              "get_diary", "get_statistics", "get_weight_history"}


DRAFT_TOOLS = {
    "log_weight": _log_weight,
    "update_profile": _update_profile,
    "change_entry": _change_entry,
    "preview_meal": _preview_meal,
    "calculate_targets": _calculate_targets,
    "update_food_preferences": _update_preferences,
    "draft_week_plan": _draft_week_plan,
    "draft_workout": _draft_workout,
}


def execute_tool(name: str, args: dict, ctx: ToolContext, pending: Draft | None) -> ToolResult:
    if name == "refresh_label":
        if not pending or pending["kind"] != "meal" or not pending.get("is_label"):
            raise ValueError("Нет этикетки для уточнения.")
        updated = _refresh_label(ctx, pending)
        return {"prediction": updated["payload"]}, updated
    if name == "review_meal":
        if not pending or pending["kind"] != "meal" or pending.get("is_label"):
            raise ValueError("Нет блюда для уточнения.")
        updated = pending.copy()
        if args.get("exclude"):
            meal = without_ingredient(
                restore_meal(pending), pending["ingredients"], args["exclude"],
                estimated=pending.get("mass_estimated", False),
            )
            updated = _meal_action(meal)
            updated["mass_estimated"] = pending.get("mass_estimated", False)
            updated["revisions"] = [*pending.get("revisions", []), f"Без {args['exclude']}"]
        if args.get("keep_weight"):
            updated["weight_accepted"] = True
        if args.get("clarified"):
            updated["clarified"] = True
        return {"prediction": updated["payload"]}, _replace_pending(pending, updated)
    if name == "get_diary":
        day = date.fromisoformat(parse_entry_date(args.get("date")))
        return {"diary": get_daily_summary(ctx.user_id, target_date=day, db_path=ctx.db_path)}, None
    if name == "get_statistics":
        end = date.fromisoformat(parse_entry_date(args.get("end_date")))
        stats = get_period_stats(ctx.user_id, days=args.get("days", 7), end_date=end, db_path=ctx.db_path)
        return {"statistics": stats}, None
    if name == "get_weight_history":
        limit = args.get("limit", 30)
        if type(limit) is not int or not 1 <= limit <= 90:
            raise ValueError("Выбери от 1 до 90 измерений.")
        return {"weights": get_weight_history(ctx.user_id, limit=limit, db_path=ctx.db_path)}, None
    if name == "get_user_state":
        return _get_user_state(ctx)
    if name == "lookup_guidelines":
        return {"guidelines": lookup_guidelines(str(args.get("topic") or "").strip())}, None
    if name == "list_workout_activities":
        return {"activities": list_workout_activities()}, None
    if name == "update_workout_duration":
        if not pending or pending["kind"] != "workout":
            raise ValueError("Нет черновика тренировки для изменения времени.")
        minutes = args["duration_min"]
        workout = pending["payload"].copy()
        workout["estimated_kcal"] = rescale_workout(workout, minutes)
        workout["duration_min"] = minutes
        revised = pending.copy()
        revised["payload"] = workout
        revised = _replace_pending(pending, revised)
        return {"workout": workout}, revised
    if name == "correct_label":
        if not pending or pending["kind"] != "meal" or not pending.get("is_label"):
            raise ValueError("Нет этикетки для уточнения.")
        updated = _correct_label(args, pending)
        return {"prediction": updated["payload"]}, updated
    if name == "revise_meal":
        if not pending or pending["kind"] != "meal":
            raise ValueError("Нет черновика блюда для уточнения.")
        if pending.get("is_label"):
            raise ValueError("Уточни данные с упаковки через correct_label, сохрани напечатанные значения.")
        updated = _revise_meal(args, pending)
        return {"prediction": updated["payload"]}, updated
    if name == "update_meal_mass":
        if not pending or pending["kind"] != "meal":
            raise ValueError("Нет черновика блюда для изменения массы.")
        grams = args.get("grams")
        if not is_finite_number(grams) or grams <= 0:
            raise ValueError("Укажи положительную массу в граммах.")
        meal = restore_meal(pending).corrected({"mass_g": grams})
        updated = pending.copy()
        updated["payload"] = meal.prediction
        updated["notes"] = [note for note in pending["notes"] if note != ESTIMATED_MASS_NOTE]
        updated["mass_estimated"] = bool(args.get("measure"))
        updated["weight_accepted"] = False
        updated["measure"] = args.get("measure", "")
        updated = _replace_pending(pending, updated)
        return {"prediction": meal.prediction}, updated
    if name not in DRAFT_TOOLS:
        raise ValueError(f"Инструмент '{name}' не разрешен.")
    if pending:
        return {
            "code": "pending_draft",
            "error": "Сначала подтверди или отмени текущий черновик.",
        }, None
    result, draft = DRAFT_TOOLS[name](args, ctx)
    if draft and "draft_id" not in draft:
        draft["draft_id"] = uuid4().hex
    return result, draft

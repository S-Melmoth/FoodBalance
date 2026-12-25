"""Records shared by the diary, planner and user interfaces."""

from typing import Literal, NotRequired, TypedDict


class Prediction(TypedDict):
    product: str | None
    mass_g: float | None
    calories_kcal: float | None
    protein_g: float | None
    fat_g: float | None
    carbs_g: float | None


class MealEntry(Prediction):
    entry_id: str
    created_at: str


class Workout(TypedDict):
    kind: str
    activity_id: str
    activity_name: str
    duration_min: float
    estimated_kcal: float
    met: NotRequired[float | None]


class WorkoutEntry(Workout):
    workout_id: str
    created_at: str


class DayTotals(TypedDict):
    totals: dict[str, float]
    missing_counts: dict[str, int]
    burned_kcal: float


class DailySummary(DayTotals):
    date: str
    entries: list[MealEntry]
    workouts: list[WorkoutEntry]
    targets: dict[str, int] | None
    remaining: dict[str, float] | None


class PeriodDay(DayTotals):
    date: str
    entries_count: int
    workouts_count: int


class PeriodStats(TypedDict):
    start_date: str
    end_date: str
    days_count: int
    logged_days: int
    total_workouts: int
    total_burned_kcal: float
    averages: dict[str, float]
    targets: dict[str, int] | None
    days: list[PeriodDay]


class MenuItem(TypedDict):
    id: str
    name: str
    mass_g: float
    nutrition_source: NotRequired[str]
    per_100g: NotRequired[dict[str, float]]


class DayPlan(TypedDict):
    weekday: str
    meals: dict[str, list[MenuItem]]
    meal_totals: dict[str, dict[str, float]]
    totals: dict[str, float]
    difference_from_target: dict[str, float]
    within_calorie_tolerance: bool


class WeekPlan(TypedDict):
    daily_targets: dict[str, int]
    catalog_source: str
    days: list[DayPlan]
    excluded_foods: NotRequired[list[str]]
    excluded_notes: NotRequired[str]
    food_preferences: NotRequired[str]
    food_exclusions: NotRequired[str]


class EntryChange(TypedDict):
    kind: str
    entry_id: str
    before: dict
    after: dict[str, float | None] | Prediction | None
    bases: NotRequired[list[dict]]


class Preferences(TypedDict):
    before: list[str]
    food_preferences: str
    food_exclusions: str


class ProfileTargets(TypedDict):
    profile: dict
    daily_targets: dict[str, int]
    prefs_provided: NotRequired[bool]
    excl_provided: NotRequired[bool]


class _DraftBase(TypedDict):
    notes: list[str]
    draft_id: NotRequired[str]
    queue: NotRequired[list["Draft"]]


class PendingMeal(_DraftBase):
    kind: Literal["meal"]
    payload: Prediction
    ingredients: NotRequired[list[dict]]
    revisions: NotRequired[list[str]]
    source: NotRequired[str | None]
    bases: NotRequired[list[dict]]
    from_text: NotRequired[bool]
    is_label: NotRequired[bool]
    label_columns: NotRequired[dict]
    mass_estimated: NotRequired[bool]
    weight_accepted: NotRequired[bool]
    measure: NotRequired[str]
    clarified: NotRequired[bool]
    confidence: NotRequired[str | None]
    alternative: NotRequired[str | None]


class PendingWorkout(_DraftBase):
    kind: Literal["workout"]
    payload: Workout


class PendingWeek(_DraftBase):
    kind: Literal["week_plan"]
    payload: WeekPlan


class PendingTargets(_DraftBase):
    kind: Literal["targets"]
    payload: ProfileTargets


class PendingPreferences(_DraftBase):
    kind: Literal["preferences"]
    payload: Preferences


class PendingChange(_DraftBase):
    kind: Literal["change"]
    payload: EntryChange


class WeightMeasurement(TypedDict):
    entry_date: str
    weight_kg: float
    before: float | None


class PendingWeight(_DraftBase):
    kind: Literal["weight"]
    payload: WeightMeasurement


Draft = PendingWeight | PendingMeal | PendingWorkout | PendingWeek | PendingTargets | PendingPreferences | PendingChange


class DraftResult(TypedDict):
    ok: bool
    summary: str
    saved_id: NotRequired[str]
    kind: NotRequired[str]
    cancelled: NotRequired[bool]
    pending_action: NotRequired[Draft]

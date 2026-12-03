"""Public Python API for FoodBalance."""

from .catalog import load_catalog
from .history import (
    get_daily_summary,
    get_history,
    get_plans,
    get_profile,
    save_plan,
    save_prediction,
    save_profile,
)
from .nutrition import Questionnaire, daily_targets
from .planning import plan_week
from .recognition import describe_meal, predict_food, read_label

__all__ = [
    "Questionnaire",
    "daily_targets",
    "describe_meal",
    "get_daily_summary",
    "get_history",
    "get_plans",
    "get_profile",
    "load_catalog",
    "plan_week",
    "predict_food",
    "read_label",
    "save_plan",
    "save_prediction",
    "save_profile",
]

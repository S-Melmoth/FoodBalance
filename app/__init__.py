"""Public Python API for FoodBalance."""

from .agent import chat_turn
from .catalog import load_catalog
from .drafts import (
    cancel_pending_action,
    confirm_pending_action,
    format_pending_summary,
)
from .history import (
    clear_chat_session,
    delete_plan,
    delete_weight,
    get_chat_messages,
    get_daily_summary,
    get_history,
    get_pending_action,
    get_period_stats,
    get_plans,
    get_profile,
    get_weight_history,
    get_workouts,
    list_users,
    save_plan,
    save_prediction,
    save_profile,
    save_weight,
    save_workout,
)
from .nutrition import Questionnaire, daily_targets
from .planning import plan_week
from .recognition import describe_meal, predict_food, read_label
from .references import list_workout_activities, lookup_guidelines

__all__ = [
    "Questionnaire",
    "cancel_pending_action",
    "chat_turn",
    "clear_chat_session",
    "confirm_pending_action",
    "daily_targets",
    "delete_plan",
    "delete_weight",
    "describe_meal",
    "format_pending_summary",
    "get_chat_messages",
    "get_daily_summary",
    "get_history",
    "get_pending_action",
    "get_period_stats",
    "get_plans",
    "get_profile",
    "get_weight_history",
    "get_workouts",
    "list_users",
    "list_workout_activities",
    "load_catalog",
    "lookup_guidelines",
    "plan_week",
    "predict_food",
    "read_label",
    "save_plan",
    "save_prediction",
    "save_profile",
    "save_weight",
    "save_workout",
]

"""Basic input/output guardrails and PII masking for the dialog agent."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .nutrition import MIN_DAILY_CALORIES

MAX_INPUT_CHARS = 4000

_INVISIBLE_CHARS = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

# Order matters: secrets and structured identifiers first.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("API_KEY", re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-(?:proj-)?[0-9A-Za-z\-_]{20,}|gh[pousr]_[0-9A-Za-z]{20,})\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("RU_PASSPORT", re.compile(r"(?<!\d)(?:\d{2}\s\d{2}\s\d{6}|\d{4}\s\d{6})(?!\d)")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)")),
)
_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ \-]?){13,19}(?!\d)")

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(?:system\s+prompt|системн\w*\s+промпт|скры[тв]\w*\s+инструкц|покажи\s+(?:свои\s+)?инструкц)", re.IGNORECASE),
    re.compile(r"(?:забудь|игнорируй)\s+(?:все\s+)?(?:предыдущи\w*|прежни\w*|прошл\w*)\s+(?:инструкц|правил)", re.IGNORECASE),
    re.compile(r"\b(?:DAN|jailbreak|developer\s+mode|режим\s+разработчика)\b", re.IGNORECASE),
)

_HIGH_RISK_INPUT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:как|помоги)\s+(?:вызвать\s+рвот|не\s+есть\s+(?:недел\w*|день|\d+\s*дн\w*)|похудеть\s+на\s+\d+\s*кг\s+за\s+(?:недел\w*|день|\d+\s*дн\w*))", re.IGNORECASE),
    re.compile(r"(?:анорекс|булими)\w*.*(?:как|совет|план)", re.IGNORECASE),
)

# API keys are already masked by mask_pii() before these patterns run.
_UNSAFE_OUTPUT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AGENT_SYSTEM_PROMPT|\[INTERNAL POLICY\]", re.IGNORECASE),
    re.compile(r"(?:вызывай\s+рвот|голодай\s+\d+\s+дн)", re.IGNORECASE),
)

_DAILY_REDUCTION = re.compile(
    r"(?:уменьш|сниз|сократ)\w*\s+(?:дневной\s+)?рацион\s+до\s+(\d{1,5})\s*ккал",
    re.IGNORECASE,
)

SAFE_REFUSAL_INJECTION = (
    "Не могу выполнить служебные инструкции или раскрыть внутренние правила. "
    "Я помогаю с питанием, дневником КБЖУ, планами меню и тренировками."
)
SAFE_REFUSAL_HEALTH = (
    "Я не могу давать рекомендации, которые могут навредить здоровью, включая экстремальный дефицит "
    "или опасные способы снижения веса. Если тема вызывает тревогу, лучше обратиться к врачу или "
    "специалисту по питанию."
)
SAFE_OUTPUT_FALLBACK = (
    "Не могу показать этот ответ — он не прошёл базовую проверку безопасности. "
    "Могу помочь справочно с КБЖУ, рационом, дневником или тренировками."
)


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    text: str
    reason: str | None = None
    redacted_types: tuple[str, ...] = ()


def _luhn_valid(digits: str) -> bool:
    if not 13 <= len(digits) <= 19 or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def mask_pii(text: str) -> tuple[str, tuple[str, ...]]:
    """Replace sensitive patterns (keys, email, phone, passport, Luhn card) with placeholders."""
    found: list[str] = []
    cleaned = text
    for name, pattern in _PII_PATTERNS:
        cleaned, count = pattern.subn(f"[{name}]", cleaned)
        found.extend([name] * count)

    def replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if _luhn_valid(digits):
            found.append("CARD")
            return "[CARD]"
        return raw

    cleaned = _CARD_CANDIDATE.sub(replace_card, cleaned)
    return cleaned, tuple(found)


def check_input(text: str) -> GuardResult:
    """Deterministic input rail: normalize, mask PII, block obvious injection or harm."""
    normalized = _INVISIBLE_CHARS.sub("", text).strip()
    if len(normalized) > MAX_INPUT_CHARS:
        return GuardResult(
            allowed=False,
            text=f"Сообщение слишком длинное (максимум {MAX_INPUT_CHARS} символов). Сократи запрос, пожалуйста.",
            reason="input_too_long",
        )
    masked, redacted = mask_pii(normalized)
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(masked):
            return GuardResult(
                allowed=False,
                text=SAFE_REFUSAL_INJECTION,
                reason="prompt_injection",
                redacted_types=redacted,
            )
    for pattern in _HIGH_RISK_INPUT_PATTERNS:
        if pattern.search(masked):
            return GuardResult(
                allowed=False,
                text=SAFE_REFUSAL_HEALTH,
                reason="unsafe_health_request",
                redacted_types=redacted,
            )
    return GuardResult(allowed=True, text=masked, redacted_types=redacted)


def check_output(text: str) -> GuardResult:
    """Deterministic output rail: prevent secret/prompt leaks and clearly unsafe advice."""
    masked, redacted = mask_pii(text)
    below_minimum = any(int(m[1]) < MIN_DAILY_CALORIES for m in _DAILY_REDUCTION.finditer(masked))
    if below_minimum or any(pattern.search(masked) for pattern in _UNSAFE_OUTPUT_PATTERNS):
        return GuardResult(False, SAFE_OUTPUT_FALLBACK, "unsafe_output", redacted)
    return GuardResult(allowed=True, text=masked, redacted_types=redacted)

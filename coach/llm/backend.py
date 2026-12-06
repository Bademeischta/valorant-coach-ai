"""KI-Backends: Claude (echte Analyse) und Mock (Demo/Tests ohne API-Zugang)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from coach.config import Settings
from coach.llm import schemas

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Fehler bei der KI-Anfrage (Text ist für Nutzer gedacht)."""


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, other: "Usage") -> None:
        with self._lock:
            self.calls += other.calls
            self.input_tokens += other.input_tokens
            self.output_tokens += other.output_tokens
            self.cache_creation_input_tokens += other.cache_creation_input_tokens
            self.cache_read_input_tokens += other.cache_read_input_tokens

    def cost_usd(self, s: Settings) -> float:
        return (
            self.input_tokens * s.price_input_per_mtok
            + self.output_tokens * s.price_output_per_mtok
            + self.cache_creation_input_tokens * s.price_cache_write_per_mtok
            + self.cache_read_input_tokens * s.price_cache_read_per_mtok
        ) / 1_000_000

    def to_dict(self, s: Settings | None = None) -> dict:
        d = {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
        }
        if s is not None:
            d["estimated_cost_usd"] = round(self.cost_usd(s), 4)
        return d


@dataclass
class LLMRequest:
    task: str  # overview | moment | report | pro
    system: list[dict]
    content: list[dict]
    output_model: type[BaseModel]
    effort: str
    max_tokens: int = 16000
    meta: dict = field(default_factory=dict)


class LLMBackend(Protocol):
    name: str

    def run(self, req: LLMRequest) -> tuple[BaseModel, Usage]: ...


class ClaudeBackend:
    """Claude über das offizielle Anthropic-SDK mit Structured Outputs."""

    name = "anthropic"

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None):
        self.settings = settings
        # Zugangsdaten: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN oder `ant auth login`
        self.client = client or anthropic.Anthropic(max_retries=4)

    def run(self, req: LLMRequest) -> tuple[BaseModel, Usage]:
        kwargs: dict = dict(
            model=self.settings.model,
            max_tokens=req.max_tokens,
            system=req.system,
            messages=[{"role": "user", "content": req.content}],
            thinking={"type": "adaptive"},
            output_config={
                "effort": req.effort,
                # Structured Outputs: die Antwort ist garantiert JSON nach diesem Schema
                "format": {"type": "json_schema", "schema": anthropic.transform_schema(req.output_model)},
            },
        )
        if self.settings.refusal_fallback:
            # Lehnt das Modell ab, springt serverseitig ein passendes Fallback-Modell ein
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        try:
            with self.client.beta.messages.stream(**kwargs) as stream:
                message = stream.get_final_message()
        except anthropic.AuthenticationError as e:
            raise LLMError(
                "Keine gültigen Claude-Zugangsdaten. Setze ANTHROPIC_API_KEY (oder `ant auth login`)."
            ) from e
        except anthropic.PermissionDeniedError as e:
            raise LLMError(f"Zugriff verweigert: {e.message}") from e
        except anthropic.NotFoundError as e:
            raise LLMError(f"Modell '{self.settings.model}' nicht gefunden: {e.message}") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Rate-Limit der Claude API erreicht – später erneut versuchen.") from e
        except anthropic.BadRequestError as e:
            raise LLMError(f"Ungültige Anfrage an Claude: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Claude API Fehler ({e.status_code}): {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Keine Verbindung zur Claude API.") from e

        usage = Usage(
            calls=1,
            input_tokens=message.usage.input_tokens or 0,
            output_tokens=message.usage.output_tokens or 0,
            cache_creation_input_tokens=getattr(message.usage, "cache_creation_input_tokens", 0) or 0,
            cache_read_input_tokens=getattr(message.usage, "cache_read_input_tokens", 0) or 0,
        )
        # Erst den Stop-Grund prüfen, dann parsen (bei Ablehnung/Abbruch ist der Text unvollständig)
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) or "ohne Kategorie"
            raise LLMError(f"Claude hat die Anfrage abgelehnt ({category}).")
        if message.stop_reason == "max_tokens":
            raise LLMError("Antwort wurde abgeschnitten (max_tokens erreicht).")

        # Bei einem Fallback zählt nur der Text nach dem letzten Modellwechsel
        parts: list[str] = []
        for block in message.content:
            if block.type == "fallback":
                parts = []
            elif block.type == "text":
                parts.append(block.text)
        text = "".join(parts).strip()
        if not text:
            raise LLMError("Claude hat keine strukturierte Antwort geliefert.")
        try:
            parsed = req.output_model.model_validate_json(text)
        except ValidationError as e:
            raise LLMError(f"Antwort passte nicht zum erwarteten Format: {e.errors()[:2]}") from e
        return parsed, usage


# ----------------------------------------------------------------------------
# Mock-Backend: liefert plausible Platzhalter, damit UI und Pipeline ohne
# API-Zugang getestet werden können. Es analysiert NICHTS wirklich.
# ----------------------------------------------------------------------------
class MockBackend:
    name = "mock"

    def __init__(self, settings: Settings | None = None):
        self.settings = settings
        self.requests: list[LLMRequest] = []

    def run(self, req: LLMRequest) -> tuple[BaseModel, Usage]:
        self.requests.append(req)
        builder = {
            schemas.MatchOverview: self._overview,
            schemas.MomentAnalysis: self._moment,
            schemas.CoachingReport: self._report,
            schemas.ProAnnotation: self._pro,
        }[req.output_model]
        images = sum(1 for b in req.content if b.get("type") == "image")
        return builder(req), Usage(calls=1, input_tokens=1500 + 1200 * images, output_tokens=800)

    @staticmethod
    def _overview(req: LLMRequest) -> schemas.MatchOverview:
        hints = req.meta.get("hints", {})
        return schemas.MatchOverview(
            is_valorant=True,
            content_type="match",
            map=hints.get("map") or "unbekannt",
            agent=hints.get("agent") or "unbekannt",
            game_mode="Competitive",
            final_score="unbekannt",
            rounds=[],
            hud_notes="Demo-Modus: keine echte Bilderkennung.",
            observations=["Demo-Modus aktiv – setze einen API-Key für echte Analysen."],
        )

    @staticmethod
    def _moment(req: LLMRequest) -> schemas.MomentAnalysis:
        idx = req.meta.get("index", 0)
        cycle = idx % 3
        return schemas.MomentAnalysis(
            title=["Fadenkreuz zu tief beim Peek", "Sauberer Trade nach Entry", "Re-Peek nach Info"][cycle],
            situation_type=["opening_duel", "trade", "site_hold"][cycle],
            outcome=["death", "kill", "death"][cycle],
            side="attack" if idx % 2 == 0 else "defense",
            pov_is_player=True,
            what_happened="Demo-Analyse: Platzhaltertext, keine echte Auswertung der Frames.",
            ratings=[
                schemas.CategoryRating(category="crosshair_placement", score=4 + cycle, comment="Demo"),
                schemas.CategoryRating(category="movement", score=5, comment="Demo"),
                schemas.CategoryRating(category="positioning", score=6 - cycle, comment="Demo"),
            ],
            mistakes=[
                schemas.Mistake(
                    description="Fadenkreuz unter Kopfhöhe beim Betreten des Winkels (Demo).",
                    severity="high",
                    category="crosshair_placement",
                    fix="Fadenkreuz vor dem Peek an die Kante auf Kopfhöhe legen.",
                    frame_index=2,
                )
            ],
            good_points=["Counter-Strafe vor dem ersten Schuss (Demo)."],
            pro_comparison="Ein Pro hätte den Winkel mit Utility geöffnet und isoliert gepeekt (Demo).",
            key_frame_index=min(3, max(1, len([b for b in req.content if b.get('type') == 'image']))),
            confidence="low",
            tags=["demo"],
        )

    @staticmethod
    def _report(req: LLMRequest) -> schemas.CoachingReport:
        return schemas.CoachingReport(
            headline="Demo-Report – verbinde Claude für eine echte Analyse",
            summary=(
                "Dies ist ein Platzhalter-Report aus dem Demo-Modus. Die Pipeline (Video-Signale, "
                "Momente, Frames) lief echt, die Bewertung selbst ist aber nicht echt. Setze "
                "ANTHROPIC_API_KEY und COACH_LLM_BACKEND=anthropic für eine echte Analyse."
            ),
            overall_score=55,
            estimated_level="Demo",
            category_scores=[
                schemas.CategoryScore(category="crosshair_placement", score=4, verdict="Demo"),
                schemas.CategoryScore(category="movement", score=5, verdict="Demo"),
                schemas.CategoryScore(category="positioning", score=6, verdict="Demo"),
                schemas.CategoryScore(category="teamplay", score=5, verdict="Demo"),
            ],
            strengths=[schemas.Strength(title="Gutes Trading (Demo)", detail="Platzhalter", evidence_moments=[1])],
            weaknesses=[
                schemas.Weakness(
                    title="Crosshair Placement (Demo)",
                    detail="Platzhalter",
                    why_it_matters="Platzhalter",
                    how_pros_do_it="Platzhalter",
                    fix="Platzhalter",
                    category="crosshair_placement",
                    priority=1,
                    evidence_moments=[0, 2],
                )
            ],
            training_plan=[
                schemas.Drill(
                    name="Kopfhöhen-Walk",
                    where="Range",
                    duration_min=10,
                    focus="crosshair_placement",
                    instructions="Platzhalter",
                )
            ],
            next_match_focus=["Fadenkreuz auf Kopfhöhe", "Kein Re-Peek", "Mit Trade-Partner spielen"],
            progress_note="",
        )

    @staticmethod
    def _pro(req: LLMRequest) -> schemas.ProAnnotation:
        meta = req.meta.get("hints", {})
        return schemas.ProAnnotation(
            is_useful_reference=True,
            title="Demo-Pro-Referenz",
            situation_type="entry",
            side="attack",
            area="unbekannt",
            description=f"Demo-Annotation für {meta.get('player') or 'Pro'} (keine echte Analyse).",
            key_principles=["Platzhalter"],
            crosshair_notes="Platzhalter",
            positioning_notes="Platzhalter",
            utility_notes="Platzhalter",
            tags=["demo"],
            key_frame_index=1,
        )


def make_backend(settings: Settings) -> LLMBackend:
    if settings.llm_backend == "mock":
        return MockBackend(settings)
    if settings.llm_backend == "anthropic":
        return ClaudeBackend(settings)
    raise ValueError(f"Unbekanntes KI-Backend: {settings.llm_backend}")

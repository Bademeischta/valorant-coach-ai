"""Pro-Wissensbasis: Coaching-Prinzipien, Agenten-Rollen, Karten, Richtwerte."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

KNOWLEDGE_DIR = Path(__file__).parent


@lru_cache
def principles() -> str:
    return (KNOWLEDGE_DIR / "coaching_principles.md").read_text(encoding="utf-8")


@lru_cache
def _yaml(name: str) -> dict:
    with open(KNOWLEDGE_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def agent_roles() -> dict:
    return _yaml("agents.yaml")


def maps() -> dict:
    return _yaml("maps.yaml")


def benchmarks() -> dict:
    return _yaml("benchmarks.yaml")


def all_agents() -> list[str]:
    return sorted(a for role in agent_roles().values() for a in role["agents"])


def canonical_agent(agent: str | None) -> tuple[str, str] | None:
    """(Rollen-Key, offizieller Name) zu einem Agentennamen, unabhängig von Groß-/Kleinschreibung."""
    if not agent:
        return None
    needle = agent.strip().lower()
    for key, role in agent_roles().items():
        for a in role["agents"]:
            if a.lower() == needle:
                return key, a
    return None


def role_of(agent: str | None) -> str | None:
    found = canonical_agent(agent)
    return found[0] if found else None


def role_brief(agent: str | None) -> str:
    found = canonical_agent(agent)
    if not found:
        return ""
    key, name = found
    role = agent_roles()[key]
    return f"{name} ist {role['role_de']}. Pro-Erwartung an die Rolle: {role['job']}"


def map_brief(map_name: str | None) -> str:
    if not map_name:
        return ""
    for name, info in maps().items():
        if name.lower() == map_name.strip().lower():
            return f"{name}: {info['sites']} Sites. {info['notes']}"
    return ""


def benchmarks_text() -> str:
    b = benchmarks()
    lines = [f"Richtwerte ({b.get('disclaimer', '')})"]
    for t in b.get("tiers", []):
        lines.append(f"- {t['tier']}: Headshot-Rate {t['headshot_rate']}; {t['expectations']}")
    lines.append("Pro-Gewohnheiten:")
    lines.extend(f"- {h}" for h in b.get("pro_habits", []))
    return "\n".join(lines)


RANKS = [
    "Eisen", "Bronze", "Silber", "Gold", "Platin", "Diamant",
    "Aufgestiegen", "Unsterblich", "Radiant",
]

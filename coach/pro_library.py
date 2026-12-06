"""Pro-Bibliothek: annotierte Ausschnitte aus Profi-Gameplay als Vergleichsmaßstab.

Jeder Pro-VOD, den du einspeist, wird in Schlüsselmomente zerlegt und von der KI als
Lernbeispiel annotiert. Bei der Analyse deines Gameplays werden passende Referenzen
(gleiche Karte, gleicher Agent/Rolle, ähnliche Situation) mitgeschickt – so lernt
der Coach mit jedem Pro-VOD dazu, ohne dass ein Modell neu trainiert werden muss.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path

from coach import knowledge
from coach.llm.schemas import SITUATION_LABELS

_ID = re.compile(r"^[a-f0-9]{12}$")


class ProLibrary:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.refs_dir = self.root / "refs"
        self.frames_dir = self.root / "frames"
        self.refs_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ CRUD
    def add(self, ref: dict, key_frame_jpeg: bytes | None = None) -> str:
        ref_id = uuid.uuid4().hex[:12]
        ref = {**ref, "id": ref_id, "created_at": time.time()}
        if key_frame_jpeg:
            (self.frames_dir / f"{ref_id}.jpg").write_bytes(key_frame_jpeg)
            ref["frame"] = f"{ref_id}.jpg"
        with self._lock:
            tmp = self.refs_dir / f"{ref_id}.json.tmp"
            tmp.write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.refs_dir / f"{ref_id}.json")
        return ref_id

    def get(self, ref_id: str) -> dict | None:
        if not _ID.match(ref_id):
            return None
        path = self.refs_dir / f"{ref_id}.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self) -> list[dict]:
        refs = []
        for path in self.refs_dir.glob("*.json"):
            try:
                refs.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(refs, key=lambda r: r.get("created_at", 0), reverse=True)

    def delete(self, ref_id: str) -> bool:
        if not _ID.match(ref_id):
            return False
        found = False
        for path in (self.refs_dir / f"{ref_id}.json", self.frames_dir / f"{ref_id}.jpg"):
            if path.exists():
                path.unlink()
                found = True
        return found

    def frame_path(self, ref_id: str) -> Path | None:
        if not _ID.match(ref_id):
            return None
        path = self.frames_dir / f"{ref_id}.jpg"
        return path if path.is_file() else None

    # -------------------------------------------------------------- Retrieval
    def retrieve(
        self,
        map_name: str | None = None,
        agent: str | None = None,
        side: str | None = None,
        situation_types: list[str] | None = None,
        k: int = 3,
    ) -> list[dict]:
        """Bestpassende Referenzen nach Karte, Agent/Rolle, Seite und Situation."""
        if k <= 0:
            return []
        map_l = (map_name or "").strip().lower()
        agent_l = (agent or "").strip().lower()
        role = knowledge.role_of(agent)
        situations = set(situation_types or [])
        scored: list[tuple[float, float, dict]] = []
        for ref in self.list():
            ann = ref.get("annotation", {})
            meta = ref.get("meta", {})
            if not ann.get("is_useful_reference", True):
                continue
            score = 0.0
            if map_l and (meta.get("map") or "").lower() == map_l:
                score += 3
            if agent_l and (meta.get("agent") or "").lower() == agent_l:
                score += 2
            elif role and knowledge.role_of(meta.get("agent")) == role:
                score += 1
            if side in ("attack", "defense") and ann.get("side") == side:
                score += 1
            if ann.get("situation_type") in situations:
                score += 2
            if score > 0:
                scored.append((score, ref.get("created_at", 0), ref))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

        # Vielfalt: nicht nur denselben Situationstyp zurückgeben
        picked: list[dict] = []
        seen_types: dict[str, int] = {}
        for _, _, ref in scored:
            st = ref.get("annotation", {}).get("situation_type", "other")
            if seen_types.get(st, 0) >= 2:
                continue
            picked.append(ref)
            seen_types[st] = seen_types.get(st, 0) + 1
            if len(picked) >= k:
                break
        return picked

    @staticmethod
    def format_ref(ref: dict) -> str:
        ann = ref.get("annotation", {})
        meta = ref.get("meta", {})
        who = " / ".join(x for x in (meta.get("player"), meta.get("team")) if x) or "Pro"
        where = ", ".join(x for x in (meta.get("map"), meta.get("agent"), ann.get("area")) if x and x != "unbekannt")
        situation = SITUATION_LABELS.get(ann.get("situation_type", "other"), ann.get("situation_type", ""))
        principles = "; ".join(ann.get("key_principles", []))
        return (
            f"[Pro-Referenz {ref.get('id')}] {who} – {situation} ({where or 'Kontext unbekannt'}): "
            f"{ann.get('description', '')}\n"
            f"Prinzipien: {principles}\n"
            f"Crosshair: {ann.get('crosshair_notes', '')} | Position: {ann.get('positioning_notes', '')} | "
            f"Utility: {ann.get('utility_notes', '')}"
        )

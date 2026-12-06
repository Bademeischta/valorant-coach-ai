# Valorant Coach AI

Du lädst eine Aufnahme deines Valorant-Gameplays hoch: ein ganzes Match, einen Clip oder ein Replay, während es abgespielt wird. Die KI schaut sich die wichtigen Momente Frame für Frame an, so wie ein Pro-Coach beim VOD-Review, und sagt dir dann klar:

- **was du gut machst**,
- **was du kacke machst** (oder freundlicher formuliert, wenn du den Ton auf „konstruktiv“ stellst),
- **wie Pros die gleiche Situation spielen würden**,
- und **was du konkret trainieren solltest**, als Trainingsplan mit Drills.

Bewertet werden Crosshair Placement, Aim & Mechanik, Movement & Peeking, Positionierung, Utility, Game Sense, Teamplay/Trades und Economy, jeweils auf einer Skala, die an Rang-Niveaus von Eisen bis Tier-1-Pro geeicht ist.

---

## Wie die Analyse funktioniert

```
Video ──► 1. Signale (lokal, kostenlos)
          │   • Tonspur: Schuss-Salven → Gefechte
          │   • Killfeed oben rechts: neue Einträge → Kills/Tode
          ▼
          2. Schlüsselmomente (max. 24, je ~5–14 s)
          ▼
          3. Match-Überblick (KI): Karte, Agent, Runden, Seite
          ▼
          4. VOD-Review pro Moment (KI, Vision): 6 Frames + Minimap
          │   gemessen an der Pro-Wissensbasis + Pro-Bibliothek
          ▼
          5. Gesamtreport (KI): Muster, Prioritäten, Trainingsplan
```

Die Videoverarbeitung (ffmpeg/OpenCV) läuft lokal. An die KI gehen nur ausgewählte Standbilder, nie das ganze Video. So bleiben die Kosten im Rahmen.

### „Trainiert an Esport-Gameplay“: was das hier konkret heißt

Ehrlich vorweg: Es gibt kein offenes Dateiformat für Valorant-Replays, und ein eigenes Modell von Grund auf mit tausenden Pro-VODs zu trainieren, würde riesige gelabelte Datensätze und GPU-Cluster brauchen. Der Coach verbindet stattdessen drei Dinge:

1. **Ein starkes Vision-Modell (Claude)**, das die Frames versteht: HUD, Minimap, Fadenkreuz-Position, Gegner, Utility.
2. **Eine Pro-Wissensbasis** (`coach/knowledge/`): Was Tier-1-Spieler konsequent richtig machen, typische Fehler pro Rang-Stufe und eine geeichte Bewertungsskala. Dieser Text ist der Maßstab bei jeder Analyse.
3. **Die Pro-Bibliothek**: Du speist Pro-VODs ein (z.B. VCT-Spieler-POVs). Der Coach zerlegt sie in Schlüsselmomente und hält fest, was der Pro vorbildlich macht. Bei deinen Analysen werden passende Pro-Momente als direkter Vergleich mitgeschickt, also gleiche Karte, gleicher Agent oder gleiche Rolle, ähnliche Situation. **Mit jedem Pro-VOD wird der Vergleich genauer**, ganz ohne Neutraining.

Die annotierten Pro-Momente liegen als JSON vor (`data/pro_library/`). Damit sind sie später auch eine Grundlage, um ein eigenes Modell zu trainieren.

---

## Schnellstart

Voraussetzungen: **Python 3.10+** und **ffmpeg** (`sudo apt install ffmpeg`, `brew install ffmpeg` oder von ffmpeg.org).

```bash
git clone <dieses-repo> valorant-coach-ai && cd valorant-coach-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Claude-Zugang: Browser-Login (Claude-Console-Konto, kein Key nötig) …
ant auth login
# … oder alternativ einen API-Key setzen
cp .env.example .env    # und ANTHROPIC_API_KEY=... eintragen

python -m coach serve
```

Dann **http://127.0.0.1:8000** öffnen, Video reinziehen und auf „Analyse starten“ klicken.

Ohne Claude-Zugang ausprobieren (Platzhalter-Bewertungen, die Videoverarbeitung läuft aber echt):

```bash
COACH_LLM_BACKEND=mock python -m coach serve
```

### Mit Docker

```bash
cp .env.example .env   # ANTHROPIC_API_KEY eintragen
docker compose up --build
```

### Kommandozeile

```bash
# Ein Match analysieren → data/cli/<name>/report.md + result.json
python -m coach analyze mein_match.mp4 --map Ascent --agent Jett --rank Gold --tone direkt

# Pro-VOD in die Pro-Bibliothek aufnehmen
python -m coach ingest-pro pro_pov.mp4 --player "Name" --team "Team" --map Ascent --agent Jett --event "VCT Masters"

# Pro-Bibliothek anzeigen
python -m coach pro-list
```

---

## Tipps für die Aufnahme

- **16:9, ideal 1080p**, aufgenommen mit OBS, Medal, NVIDIA ShadowPlay, AMD ReLive o.ä.
- **Spielsound mit aufnehmen.** Daran erkennt der Coach die Gefechte. Voice-Chat stört nicht, schadet aber auch nicht.
- **Standard-HUD und Standard-Minimap** funktionieren am besten. Bei stark abweichendem HUD kannst du die Regionen in der `.env` anpassen (`COACH_MINIMAP_ROI`, `COACH_KILLFEED_ROI`).
- **Keine Facecam/Overlays** über Minimap oder Killfeed.
- Für Replays: Replay im Client abspielen und dabei aufnehmen. Am besten aus deiner Ego-Perspektive.

## Kosten

Jede Analyse ruft die Claude API auf. Standard ist `claude-opus-5-5` mit 24 Momenten à 6 Frames. Grob gerechnet kostet ein komplettes Match damit etwa **2–4 USD**. Die tatsächlichen Kosten stehen unten in jedem Report. Günstiger geht es so:

- `COACH_MAX_MOMENTS=12` analysiert nur die 12 wichtigsten Gefechte.
- `COACH_FRAMES_PER_MOMENT=4`
- `COACH_EFFORT_MOMENT=low`
- `COACH_MODEL=claude-sonnet-5-5` ist ein günstigeres Modell, die Analyse wird damit aber etwas weniger tief.

Wissensbasis und Anleitungen werden per Prompt-Caching wiederverwendet. Zusätzlich ist der serverseitige Fallback aktiv: Lehnt das Modell eine Anfrage ab, springt automatisch ein anderes Modell ein. Abschalten lässt er sich mit `COACH_REFUSAL_FALLBACK=false`.

## Konfiguration

Alle Einstellungen laufen über Umgebungsvariablen oder die `.env` (siehe `.env.example`):

| Variable | Standard | Bedeutung |
|---|---|---|
| `COACH_LLM_BACKEND` | `anthropic` | `anthropic` für echte Analysen, `mock` für Demo ohne KI |
| `COACH_MODEL` | `claude-opus-5-5` | Claude-Modell |
| `COACH_EFFORT_MOMENT` / `_REPORT` / `_OVERVIEW` | `medium` / `high` / `low` | Denktiefe pro Schritt |
| `COACH_MAX_MOMENTS` | `24` | Maximale Anzahl analysierter Momente |
| `COACH_FRAMES_PER_MOMENT` | `6` | Frames pro Moment (2–12) |
| `COACH_FRAME_WIDTH` | `1280` | Breite der Frames für die KI |
| `COACH_LLM_CONCURRENCY` | `4` | Parallele KI-Anfragen |
| `COACH_DATA_DIR` | `data` | Speicherort für Uploads, Reports und die Pro-Bibliothek |
| `COACH_MAX_UPLOAD_MB` | `8192` | Maximale Uploadgröße |

## Projektstruktur

```
coach/
  video/        probe.py, audio.py (Schusserkennung), hud.py (Killfeed), moments.py, frames.py
  knowledge/    coaching_principles.md (Pro-Wissensbasis), agents.yaml, maps.yaml, benchmarks.yaml
  llm/          schemas.py (strukturierte Ausgaben), prompts.py, backend.py (Claude + Mock)
  pipeline.py   Orchestrierung: Signale → Momente → Überblick → Analysen → Report
  pro_library.py Pro-Referenzen speichern und passend abrufen
  jobs.py       Job-Speicher + Hintergrund-Worker
  api.py        FastAPI (REST + Web-UI)
  web/          Oberfläche (HTML/CSS/JS ohne Build-Schritt)
tests/          Tests mit synthetischem Video, Mock-KI und simuliertem Claude-Server
```

Die Wissensbasis kannst du direkt bearbeiten, etwa nach einem Patch mit neuen Preisen, neuen Agenten oder einem geänderten Map-Pool. Sie wird beim nächsten Start geladen.

## Grenzen

- Die KI sieht **Standbilder**, kein flüssiges Video. Feinheiten wie exaktes Counter-Strafe-Timing oder Recoil-Kontrolle leitet sie aus Frame-Folgen ab. Das ist eine gute Einschätzung, aber keine Messung.
- Die Gefechtserkennung ist eine Heuristik. Laute Musik im Video oder ein ungewöhnliches HUD können Momente verfehlen. Wo kein Signal gefunden wird, verteilt der Coach Stichproben gleichmäßig übers Video.
- Kommunikation und Absprachen im Team sieht man im Video meist nicht. Deshalb bewertet der Coach sie nur, wenn sie erkennbar sind.
- Zahlen in der Wissensbasis (Preise, Timer) entsprechen einem bekannten Patch-Stand und können sich ändern.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Die Tests erzeugen ein synthetisches Video mit Schuss-Salven und Killfeed-Einträgen. Damit prüfen sie Signalerkennung, Pipeline, API und die Claude-Anbindung, Letztere gegen einen simulierten API-Server, also ohne Netz und ohne Key.

---

Valorant Coach AI ist ein Fan-Projekt und steht in keiner Verbindung zu Riot Games. VALORANT ist eine Marke von Riot Games, Inc. Pro-VODs nur im Rahmen der jeweiligen Nutzungsrechte verwenden.

# Valorant Coach AI

Lade eine Videoaufnahme eines Valorant-Matches, eines Clips oder eines im Client abgespielten Replays hoch. Der Coach sucht Schlüsselszenen und vergleicht sie lokal mit einem Modell aus annotierten Spielszenen. Der Report verlinkt Zeitstempel im Video, zeigt ähnliche Trainingsbeispiele und bündelt mögliche Stärken, Fehler und Korrekturen. Drills erscheinen, wenn die Annotationen passende Übungen enthalten.

Das Modell lernt aus den Trainingsbeispielen. Es speichert Bild- und Bewegungsmerkmale und sucht bei der Analyse nahe Beispiele. Die Arbeit läuft auf der CPU. Videodaten und Annotationen bleiben auf dem Rechner.

## Schnellstart

Voraussetzungen sind **Python 3.10+** sowie **ffmpeg** und **ffprobe** im `PATH`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m coach train manifest.json
python -m coach serve
```

Öffne lokal `http://127.0.0.1:8000`. In Codex Cloud verwende beim App-Start `--port 8765`, da Port 8000 für die Plattform reserviert ist. Die Weboberfläche benötigt keinen separaten Build.

Der Checkout enthält keine Esport-Aufnahmen und kein trainiertes Modell. Mit dem Demo-Modus kannst du die Oberfläche und die Videoverarbeitung ausprobieren. Die Bewertungen darin sind Platzhalter.

```bash
COACH_LLM_BACKEND=mock python -m coach serve
```

## Das Modell trainieren

Schneide oder markiere kurze, aussagekräftige Szenen aus Valorant-VODs, die du verwenden darfst. Annotiere sie aus Sicht der jeweiligen Spielerin oder des jeweiligen Spielers. Erfasse Szenen, die sich visuell ähneln, aber unterschiedliche Entscheidungen zeigen. Nimm Szenen aus mehreren Matches auf und bewahre ganze Matches für die spätere Qualitätsprüfung auf. So kannst du prüfen, wie sich das Modell bei unbekannten Aufnahmen verhält.

Lege eine UTF-8-JSON-Datei an, die pro Szene einen Eintrag enthält. `video` ist der Pfad zur Videodatei relativ zu diesem Manifest. `start` und `end` sind Sekunden im Video. `source` bezeichnet die Herkunft des Beispiels und erscheint im Report. Das Feld `analysis` folgt dem Schema [MomentAnalysis](coach/llm/schemas.py).

```json
[
  {
    "video": "vods/match-ascent.mp4",
    "start": 80.5,
    "end": 86.0,
    "source": "Beispielquelle, Ascent, Runde 3",
    "analysis": {
      "title": "Nach dem Opening wieder raus",
      "situation_type": "opening_duel",
      "outcome": "kill",
      "side": "defense",
      "pov_is_player": true,
      "what_happened": "Nach dem ersten Kill zieht sich die Spielerin hinter Deckung zurück.",
      "ratings": [
        {
          "category": "positioning",
          "score": null,
          "comment": "Deckung nach dem ersten Kontakt genutzt."
        }
      ],
      "mistakes": [],
      "good_points": ["Überzahl nach dem Opening erhalten."],
      "pro_comparison": "Den gewonnenen Raum halten und den nächsten Kontakt zusammen mit dem Teammate spielen.",
      "key_frame_index": 1,
      "confidence": "high",
      "tags": ["Ascent", "Opening"]
    }
  }
]
```

Das Beispiel zeigt das Format. Ersetze den Videopfad, die Herkunft und die Annotation durch Daten aus deinem VOD. Erfasste Fehler können `why_it_matters` für die Auswirkung und optional einen `drill` mit `name`, `where`, `duration_min`, `focus` und `instructions` enthalten.

```bash
python -m coach train manifest.json
```

Standardmäßig schreibt der Befehl das trainierte Modell nach `data/valorant-model.json`. Setze für einen anderen Pfad sowohl `--output` beim Training als auch `COACH_MODEL_PATH` beim App-Start. Wiederhole das Training nach Änderungen am Manifest.

### Kommandozeile

```bash
python -m coach analyze mein_match.mp4 --map Ascent --agent Jett --tone direkt
```

Die Kommandozeile legt `report.md` und `result.json` unter `data/cli/<name>/` ab. Dort lassen sich Analyse und referenzierte Szenen auch ohne Weboberfläche prüfen.

### Docker

Erstelle die bereits von Docker Compose erwartete Konfigurationsdatei mit `cp -n .env.example .env`. Lege das Trainingsmanifest und seine Videodateien unter `data/train/` ab.

```bash
docker compose run --build --rm coach python -m coach train /app/data/train/manifest.json
docker compose up
```

Docker Compose stellt den gemeinsamen Datenordner für das Training und die App unter `/app/data` bereit. Du kannst auch ein lokal trainiertes Modell unter `data/valorant-model.json` ablegen.

## Hinweise zur Analyse

- Nimm in 16:9 mit Spielton und Standard-HUD auf. Killfeed und Ton helfen dem Coach, Schlüsselszenen zu finden. Vermeide Overlays über Minimap und Killfeed.
- Die Zuordnung zu einem Trainingsclip ist eine Einschätzung anhand visueller und zeitlicher Ähnlichkeit. Prüfe den verlinkten Moment im eigenen Video. Map, Agent, Runde, Spielerperspektive und Ausgang eines Duells können sich zwischen den Videos unterscheiden.
- Szenen mit geringer Ähnlichkeit bleiben ohne Bewertung. Das Modell liefert keinen kalibrierten Rang oder Gesamtscore. Die Qualität hängt von der Vielfalt und Genauigkeit der Trainingsannotation ab.

## Konfiguration

Siehe [.env.example](.env.example). Wichtige Variablen sind `COACH_LLM_BACKEND` (`local` oder `mock`), `COACH_MODEL_PATH`, `COACH_DATA_DIR`, `COACH_MAX_MOMENTS` und `COACH_MAX_UPLOAD_MB`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Die Tests erzeugen synthetische Videos. Sie prüfen Video-Signale, Frame-Extraktion, Uploads und Reports. Für eine Bewertung der Coaching-Qualität brauchst du eigene, separat annotierte Spielaufnahmen.

Valorant Coach AI ist ein Fan-Projekt. VALORANT ist eine Marke von Riot Games, Inc.

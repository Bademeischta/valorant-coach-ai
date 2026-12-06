# Valorant Coach AI

Lade eine fertige Videoaufnahme eines Valorant-Matches, eines Clips oder eines im Client abgespielten Replays hoch. Der Coach zeigt Schlüsselmomente und misst die Bildbewegung vor akustischen Schusskandidaten. Die Analyse läuft lokal auf der CPU. Videodaten und Annotationen bleiben auf dem Rechner.

## Schnellstart

Voraussetzungen sind **Python 3.10+** sowie **ffmpeg** und **ffprobe** im `PATH`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m coach serve
```

Öffne lokal `http://127.0.0.1:8000`. Die Weboberfläche benötigt keinen separaten Build.

Die lokalen Messwerte funktionieren direkt nach der Installation. Der separate Demo-Modus erzeugt Platzhalter für die Entwicklung der Oberfläche.

```bash
COACH_LLM_BACKEND=mock python -m coach serve
```

## Bildbewegung vor Schusskandidaten

Die Tonspur liefert Zeitpunkte kurzer, gebündelter Geräusche. Ein optischer Bildvergleich schätzt anhand von Bildmerkmalen, wie stark sich die Szene in den unmittelbar vorhergehenden Frames verschiebt. Der Report zeigt, wie viele Kandidaten eine messbare Bildbewegung hatten und bei wie vielen diese hoch war. Fehlende Tonspur, zu wenige Bildmerkmale und uneindeutige Kandidaten erscheinen als fehlende Messwerte.

Ein Kandidat kann auch von einem anderen Spieler, Utility oder der Tonmischung stammen. Aufnahme und Spielton müssen für die zeitliche Zuordnung synchron sein. Bildbewegung kann durch Kameradrehung, Bewegung der Spielfigur oder einen Perspektivwechsel entstehen. Die Kennzahl erlaubt daher keine Aussage über den Anteil eigener Schüsse in Bewegung oder über Counter-Strafing. Die Schwellen sind heuristisch und noch nicht an annotierten Valorant-Matches kalibriert.

Dieselbe Messung lässt sich auf eigenen und Pro-POV-Videos ausführen. Die Ausgabe enthält pro Video die Anzahl messbarer und offener Kandidaten, Zeitstempel und den Anteil hoher Bildbewegung unter den messbaren Kandidaten. Für einen Vergleich sind vollständige POVs mit vergleichbarer Auflösung, Bildrate und Tonmischung geeignet. Die App liefert keine vorgefertigten Pro-Grenzwerte.

```bash
python -m coach measure-motion mein_match.mp4 pro_pov.mp4
```

## Experimentelle Szenenreferenzen

Ein optionales Modell speichert Bild- und Bewegungsmerkmale annotierter VOD-Ausschnitte. Bei visueller Ähnlichkeit zeigt der Report die Trainingsszene separat als Referenz. Ihre Annotationen beschreiben die Referenzszene. Die Kennzahlen und der Bericht über deine Aufnahme funktionieren auch ohne diese Modelldatei.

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

Standardmäßig schreibt der Befehl das trainierte Modell nach `data/valorant-model.json`. Setze für einen anderen Pfad entweder `COACH_MODEL_PATH` beim Training und App-Start oder `--output` beim Training und `COACH_MODEL_PATH` beim App-Start. Wiederhole das Training nach Änderungen am Manifest.

### Kommandozeile

```bash
python -m coach analyze mein_match.mp4 --map Ascent --agent Jett --tone direkt
```

Die Kommandozeile legt `report.md` und `result.json` unter `data/cli/<name>/` ab. Dort lassen sich Analyse und referenzierte Szenen auch ohne Weboberfläche prüfen.

### Docker

Erstelle die bereits von Docker Compose erwartete Konfigurationsdatei mit `cp -n .env.example .env` und starte die App mit `docker compose up --build`. Für optionale Szenenreferenzen legst du das Trainingsmanifest und seine Videodateien unter `data/train/` ab.

```bash
docker compose run --build --rm coach python -m coach train /app/data/train/manifest.json
docker compose up
```

Docker Compose stellt den gemeinsamen Datenordner für das Training und die App unter `/app/data` bereit. Du kannst auch ein lokal trainiertes Modell unter `data/valorant-model.json` ablegen.

## Hinweise zur Analyse

- Nimm in 16:9 mit Spielton und Standard-HUD auf. Killfeed und Ton helfen dem Coach, Schlüsselszenen zu finden. Vermeide Overlays über Minimap und Killfeed.
- Die Analyse verwendet Schusskandidaten aus dem Ton und Änderungen im Bild. Karte und Agent kannst du im Upload angeben. Runden, eigene Tode, Utility und Minimap-Position werden derzeit nicht erkannt.

## Konfiguration

Siehe [.env.example](.env.example). Wichtige Variablen sind `COACH_LLM_BACKEND` (`local` oder `mock`), `COACH_MODEL_PATH`, `COACH_DATA_DIR`, `COACH_MAX_MOMENTS` und `COACH_MAX_UPLOAD_MB`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Die Tests erzeugen synthetische Videos für Video-Signale, Bildbewegung, Frame-Extraktion, Uploads und Reports. Für die Qualitätsprüfung markiere in zurückgehaltenen Matches, ob der jeweilige Ton vom eigenen Schuss stammt und ob sich die Kamera unmittelbar davor bewegt. Vergleiche die Markierungen mit den Zeitstempeln und vermerke Treffer, Fehlalarme und offene Messungen separat.

Valorant Coach AI ist ein Fan-Projekt. VALORANT ist eine Marke von Riot Games, Inc.

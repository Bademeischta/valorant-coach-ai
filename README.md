# Valorant Coach AI

Lade eine fertige Videoaufnahme eines Valorant-Matches, eines Clips oder eines im Client abgespielten Replays hoch. Der Coach findet deine eigenen Schüsse und misst, ob du dich dabei bewegt hast – also ob dein Counter-Strafing sitzt. Die Analyse läuft lokal auf der CPU. Videodaten bleiben auf dem Rechner.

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

## Schüsse in Bewegung (Counter-Strafing)

In Valorant streuen Waffen in Bewegung extrem. Der Coach misst deshalb für jeden eigenen Schuss, ob du dich in den 0,2 Sekunden davor noch bewegt hast:

1. **Schusskandidaten aus dem Ton:** Jeder scharfe Knall in der Tonspur ist ein Kandidat, auch einzelne Taps.
2. **Eigener Schuss?** Direkt nach dem eigenen Schuss springen Waffenmodell (Rückstoß, Mündungsfeuer) und Munitionsanzeige. Bei Gegnerschüssen, Teammates und Utility passiert dort nichts – diese Geräusche fallen raus. Mitten im Spray verdeckt der Rückstoß den nächsten Schuss, deshalb zählen Kugeln direkt nach einem eigenen Schuss mit.
3. **Maus oder Körper?** Getrackte Bildpunkte werden über das feste Valorant-Sichtfeld (103°) in Blickrichtungen umgerechnet. Eine reine Kameradrehung bewegt alle Richtungen gleich, egal wie weit ein Objekt entfernt ist. Was diese Drehung nicht erklärt – nahe Objekte ziehen schneller vorbei als ferne, beim Vorwärtslaufen läuft das Bild auseinander –, ist Körperbewegung. Zusätzlich wird das Wippen der Waffe gemessen (außer direkt nach einem Schuss, da wackelt sie vom Rückstoß).
4. **Richtung:** Aus Drehung und Bewegung gemeinsam (Essential-Matrix) ergibt sich, ob du seitlich (A/D), vor/zurück (W/S), diagonal oder im Sprung geschossen hast.

Ein Flick direkt vor dem Schuss zählt deshalb **nicht** als Fehler, Laufen, Gehen, Abbremsen und Springen schon.

**Der Report zeigt:**

- den Anteil der eigenen Schüsse in Bewegung, zusätzlich nur für den ersten Schuss jedes Duells,
- Bewegungsrichtung und Schussart (Tap, Burst, Spray), inklusive Sprays, die du in Bewegung begonnen hast,
- eine Galerie aller eigenen Schüsse mit Vorschaubild kurz vor dem Schuss, filterbar und mit einem Klick im Video abspielbar,
- deinen Verlauf über alle analysierten Matches als Diagramm und als Vergleich mit der letzten Analyse,
- nach der Kalibrierung eine Einschätzung mit passenden Drills, etwa „Schüsse in Bewegung“ oder „Schüsse im Sprung“, mit Tipps je nach Richtung.

### HUD wird automatisch erkannt

Welche Bildbereiche bei deinen Schüssen zucken, findet der Coach pro Video selbst: Er vergleicht über viele Schussgeräusche, welche Stellen direkt nach dem Knall sprunghaft reagieren. So funktioniert die Erkennung auch mit anderer HUD-Skalierung, Auflösung oder Linkshänder-Waffenmodell. Im Report kannst du unter „HUD automatisch erkannt“ ansehen, was gefunden wurde (rot = reagiert auf Schüsse, grün = Bereich für die Bewegungsmessung). Sind zu wenige eigene Schüsse im Video (etwa unter einem Drittel der Geräusche), gelten die eingestellten Kästen.

### Kalibrieren (ca. 10 Minuten, einmalig)

Ohne Kalibrierung arbeitet der Coach mit Standardschwellen und gibt nur Zahlen aus, kein Urteil. Mit vier kurzen Range-Clips passt er die Schwellen an deine Aufnahme an (Auflösung, Bildrate, HUD) und zeigt dir, wie zuverlässig die Messung bei dir ist.

Nimm in der Range mit deinen normalen Aufnahme-Einstellungen je einen Clip von 30–60 Sekunden auf, mit Blick auf eine Szene mit Struktur (keine leere Wand). Gib in jedem Clip mindestens 10 einzelne Schüsse ab:

| Clip | Was du machst |
|---|---|
| Stehend | Stillstehen und schießen |
| Im Laufen | Dauerhaft seitlich laufen (A/D) und dabei schießen |
| Counter-Strafe | Laufen, Gegentaste antippen, im Stillstand schießen, weiterlaufen |
| Flick | Stillstehen, Maus schnell zu einem Ziel reißen, schießen |

**Im Browser:** Tab „Kalibrierung“ öffnen, die Clips in die vier Felder ziehen, „Kalibrieren“ klicken. Die Seite zeigt danach pro Clip-Art, wie viele Schüsse richtig erkannt wurden.

**Oder per Kommandozeile:**

```bash
python -m coach calibrate --still stehend.mp4 --moving laufend.mp4 \
  --counter-strafe counterstrafe.mp4 --flick flick.mp4
```

Das Ergebnis landet in `data/calibration.json` und wird bei jeder Analyse automatisch verwendet. Liegt ein Wert deutlich unter 100 %, prüfe zuerst die HUD-Bereiche.

### HUD-Bereiche prüfen

```bash
python -m coach hud-check mein_match.mp4 --time 30
```

Das erzeugt `hud-check.jpg` mit den Bereichen, die auch die Analyse verwenden würde, inklusive automatischer Erkennung. Willst du feste Kästen erzwingen, setze `COACH_AUTO_HUD=false` und in der `.env` z.B. `COACH_WEAPON_ROI=0.58,0.55,0.98,0.90` oder `COACH_AMMO_ROI=0.58,0.90,0.76,0.99` (normierte Koordinaten x0,y0,x1,y1).

### Vergleich mit Pro-POVs

Dieselbe Messung lässt sich auf eigene und Pro-Aufnahmen anwenden:

```bash
python -m coach measure-motion mein_match.mp4 pro_pov.mp4 [--events]
```

Für einen fairen Vergleich sollten Auflösung, Bildrate und Tonmischung ähnlich sein. Die App liefert keine vorgefertigten Pro-Grenzwerte.

### Grenzen

- Die Messung braucht synchronen Spielton. Ohne Ton keine Schüsse.
- Rauch, Blitze und sehr dunkle Szenen ohne Struktur lassen sich nicht messen und erscheinen als „unklar“.
- Am höchsten Punkt eines Sprungs bewegt sich das Bild kaum – solche Schüsse werden oft nicht als Sprung erkannt.
- Die Tests prüfen die Messung an gerenderten 3D-Szenen mit bekannter Bewegung. Wie gut sie bei deinen Aufnahmen trifft, zeigt die Kalibrierung.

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
- Die Analyse verwendet Schussgeräusche aus dem Ton, Waffenmodell, Munitionsanzeige und die Bewegung im Bild. Karte und Agent kannst du im Upload angeben. Runden, eigene Tode, Utility und Minimap-Position werden derzeit nicht erkannt.

## Konfiguration

Siehe [.env.example](.env.example). Wichtige Variablen sind `COACH_LLM_BACKEND` (`local` oder `mock`), `COACH_MODEL_PATH`, `COACH_DATA_DIR`, `COACH_MAX_MOMENTS` und `COACH_MAX_UPLOAD_MB`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Die Tests erzeugen synthetische Videos: einfache Signale für Ton und Killfeed sowie gerenderte 3D-Ego-Perspektiven mit bekannter Bewegung (stehen, laufen, gehen, Flick, Counter-Strafe), Waffenmodell, Munitionsanzeige und Gegnerschüssen. Für die Qualitätsprüfung mit echtem Material markiere in einem zurückgehaltenen Match, welche Schüsse von dir kamen und ob du dich dabei bewegt hast, und vergleiche das mit dem Report.

Valorant Coach AI ist ein Fan-Projekt. VALORANT ist eine Marke von Riot Games, Inc.

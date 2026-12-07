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

In Valorant streuen Waffen in Bewegung extrem. Der Coach misst deshalb für jeden eigenen Schuss, ob du dich unmittelbar davor noch bewegt hast:

1. **Schusskandidaten aus dem Ton:** Jeder scharfe Knall in der Tonspur ist ein Kandidat, auch einzelne Taps.
2. **Eigener Schuss nur bei fallender Munition:** Der Coach liest die Munitionsanzeige (eigene Ziffernerkennung) und zählt einen Knall nur dann als deinen Schuss, wenn die Munition genau dann sinkt. Ein Sprung um 3 Patronen bestätigt höchstens 3 Knalle. Steigt die Zahl (6 → 12), war das **Nachladen**, kein Schuss. Ein großer Sprung ist ein Waffenwechsel. Gegner, Teammates, Treffer-Sounds und Utility fallen raus, weil sich deine Munition dabei nicht ändert. Sind Ton und Bild der Aufnahme gegeneinander versetzt (bei OBS & Co. oft 50–150 ms), misst der Coach den Versatz an den Munitionswechseln und gleicht ihn aus; der Report zeigt ihn unter „Erkannte Bildbereiche ansehen“. Jeder Schuss braucht seine eigene Bestätigung; ein erkannter Schuss macht vorher abgelehnte Geräusche nicht nachträglich zur Salve. Ist die Anzeige im Video kaum lesbar (unter 20 % der Messpunkte), gibt der Coach keine Schussquote aus.
3. **Maus oder Körper?** Getrackte Bildpunkte werden über das Sichtfeld in Blickrichtungen umgerechnet. Eine reine Kameradrehung bewegt alle Richtungen gleich, egal wie weit ein Objekt entfernt ist. Was diese Drehung nicht erklärt (nahe Objekte ziehen schneller vorbei als ferne, beim Vorwärtslaufen läuft das Bild auseinander), ist Körperbewegung. Gezählt wird das nur, wenn ganze Bildregionen es zeigen; einzelne falsch verfolgte Punkte an Kanten reichen nicht.
4. **Salven:** Folgeschüsse (weniger als 0,22 s nach dem vorigen) zählen erst bei deutlich mehr Bewegung als „in Bewegung“, dazwischen als „unklar“ – der Rückstoß allein erzeugt schon etwas scheinbare Bewegung.
5. **So nah am Schuss wie möglich:** Es entscheidet allein das letzte Bildpaar vor dem Schuss (bei 60 fps die letzten ~17 ms, höchstens 90 ms vor dem Knall). Ältere Frames werden nur genutzt, um anzuzeigen, wie viele Millisekunden vor dem Schuss du gestoppt hast. Ein sauberer Counter-Strafe 70 ms vor dem Schuss zählt also als „stehend“.
6. **Richtung:** Aus Drehung und Bewegung gemeinsam (Essential-Matrix, gemittelt über bis zu fünf Bildpaare) ergibt sich, ob du seitlich (A/D), vor/zurück (W/S), diagonal oder im Sprung geschossen hast.

Ein Flick direkt vor dem Schuss zählt deshalb **nicht** als Fehler, Laufen, Gehen, Abbremsen und Springen schon.

**Der Report zeigt:**

- den Anteil der eigenen Schüsse in Bewegung, zusätzlich nur für den ersten Schuss jedes Duells,
- erkanntes Nachladen, die Munition vor und nach jedem Schuss und den typischen Abstand zwischen Stopp und Schuss,
- Bewegungsrichtung und Schussart (Tap, Burst, Spray), inklusive Sprays, die du in Bewegung begonnen hast,
- eine Galerie aller eigenen Schüsse mit Vorschaubild kurz vor dem Schuss, filterbar und mit einem Klick im Video abspielbar,
- deinen Verlauf über alle analysierten Matches,
- **erst nach bestandener Prüfung** (siehe unten) eine Einschätzung mit Drills, etwa „Schüsse in Bewegung“ oder „Schüsse im Sprung“. Bis dahin sind alle Zahlen als **experimentell** markiert und der Coach fällt kein Urteil.

### Auflösung, gestrecktes Bild und schwarze Balken

Valorant muss nicht in 16:9 laufen. Bei 1920×1324, 1280×1024 und ähnlichen Formaten macht der Coach Folgendes:

- Das Bild wird **nicht** auf 16:9 gestaucht. Die Messung arbeitet im Seitenverhältnis der Aufnahme. Gestaucht würde eine reine Mausdrehung wie Laufen aussehen.
- Schwarze Balken (Letterbox/Pillarbox) werden erkannt und abgeschnitten.
- HUD-Bereiche werden auf das Seitenverhältnis umgerechnet; Waffenmodell und Munitionsanzeige werden ohnehin pro Video gesucht.
- Das **Sichtfeld** folgt Valorants Regel: Das vertikale Sichtfeld ist fest, schmalere Formate zeigen seitlich weniger (16:9 = 103°, 1920×1324 ≈ 91,4°, 4:3 ≈ 86,6°). Zur Kontrolle wird es zusätzlich aus den Mausdrehungen im Video geschätzt; nur wenn diese Schätzung deutlich abweicht (z.B. gezoomte Aufnahme), gilt sie.

Die Monitorfrequenz (z.B. 180 Hz) spielt keine Rolle, nur die Bildrate der Aufnahme. 60 fps sind ideal, 30 fps gehen auch.

### HUD wird automatisch erkannt

Welche Bildbereiche bei deinen Schüssen zucken und wo die Munitionszahl steht, findet der Coach pro Video selbst: Er sucht Zahlen, die bei Schussgeräuschen um 1–3 sinken. So funktioniert die Erkennung auch mit anderer HUD-Skalierung, Auflösung oder Linkshänder-Waffenmodell. Im Report kannst du unter „HUD automatisch erkannt“ ansehen, was gefunden wurde: rot reagiert auf Schüsse, grün ist der Bereich für die Bewegungsmessung, und neben dem Munitionskasten steht die gelesene Zahl.

### HUD und Munition prüfen (zuerst machen)

```bash
python -m coach hud-check mein_match.mp4 --time 30
```

Das erzeugt `hud-check.jpg` mit den Bereichen, die auch die Analyse verwendet, und gibt Auflösung, Sichtfeld und die gelesene Munition aus. **Steht dort „Munition: nicht lesbar“ oder eine falsche Zahl, kann der Coach deine eigenen Schüsse nicht bestätigen.** Dann den Munitionskasten in der `.env` setzen, z.B. `COACH_AUTO_HUD=false` und `COACH_AMMO_ROI=0.58,0.90,0.76,0.99` (normierte Koordinaten x0,y0,x1,y1).

### Kalibrieren und prüfen (ca. 15 Minuten, einmalig)

Ohne Kalibrierung arbeitet der Coach mit Standardschwellen. Die Kalibrierung passt die Schwellen an deine Aufnahme an (Auflösung, Bildrate, HUD). Die anschließende Prüfung an **neuen** Clips zeigt, ob die Schwellen auch auf Aufnahmen funktionieren, die nicht zum Einstellen benutzt wurden. Erst dann erscheinen Urteile und Drills.

Nimm in der Range mit deinen normalen Aufnahme-Einstellungen je einen Clip von 30–60 Sekunden auf, mit Blick auf eine Szene mit Struktur (keine leere Wand). Gib in jedem Clip mindestens 10 einzelne Schüsse mit kurzer Pause ab (Salven gehen auch, bewertet wird aber nur der erste Schuss jeder Salve: Bei Folgeschüssen verfälscht der Rückstoß die Messung, und oft läuft man da schon wieder los):

| Clip | Was du machst |
|---|---|
| Stehend | Stillstehen (keine Bewegungstaste) und schießen |
| Im Laufen | In **eine** Richtung durchlaufen (nur A oder nur D halten) und dabei schießen. Nicht hin und her wechseln: Beim Richtungswechsel stehst du kurz still. |
| Counter-Strafe (optional) | Laufen, Gegentaste antippen, im Stillstand schießen, weiterlaufen – wird ausgewertet, aber nicht als Bedingung |
| Flick | Stillstehen, Maus schnell zu einem Ziel reißen, schießen |

**Die Kalibrierung gilt nur, wenn sie besteht.** Geprüft werden Stehend, Laufen und Flick – die lassen sich zuverlässig ausführen. Der Counter-Strafe-Clip ist keine Bedingung, sondern dein erstes Ergebnis: wie viele deiner Counter-Strafes beim ersten Schuss wirklich gestanden haben. Bedingungen pro geprüfter Clip-Art: mindestens 8 messbare Einzelschüsse bzw. erste Schüsse einer Salve, mindestens 85 % der laut Munitionsanzeige abgegebenen Kugeln einem Schussgeräusch zugeordnet, 85 % richtig eingeordnet, höchstens 30 % „unklar“; Stehen und Laufen müssen sich zu mindestens 90 % trennen lassen. Die Schwellen liegen mindestens bei 2,5 °/s (still) bzw. 3,5 °/s (bewegt) – darunter ist bei echten Aufnahmen nur Messrauschen. Die Kalibrierung lernt außerdem, wie stark schnelle Flicks die Messung verfälschen (Drehausgleich). Fällt sie durch, nennt der Coach die Gründe und arbeitet weiter mit Standardschwellen. Unter „Details pro Clip“ steht, ob die Munition gelesen wurde, wie viele Kugeln sie zeigt und ob der Ton versetzt war. „Munition sinkt nicht“ heißt meist: In der Range ist „Unendliche Munition“ an. Denselben Clip als „stehend“ und „laufend“ einzureichen wird abgelehnt.

**Im Browser:** Tab „Kalibrierung“ öffnen, die Clips in die Felder ziehen, „Kalibrieren“ klicken. Nach bestandener Kalibrierung erscheint das Formular „Prüfen“ für die zweite Runde.

**Oder per Kommandozeile:**

```bash
# 1. Kalibrieren
python -m coach calibrate --still stehend.mp4 --moving laufend.mp4 \
  --counter-strafe counterstrafe.mp4 --flick flick.mp4
# 2. Neue Clips aufnehmen (andere Stelle in der Range) und prüfen
python -m coach validate --still stehend2.mp4 --moving laufend2.mp4 \
  --counter-strafe counterstrafe2.mp4
```

Das Ergebnis landet in `data/calibration.json` und wird bei jeder Analyse verwendet, aber nur für Videos im selben Seitenverhältnis wie die Range-Clips. Wechselst du z.B. von 1920×1080 auf 1920×1324, gilt die alte Kalibrierung nicht mehr und der Report ist wieder experimentell. Clips, die schon zum Kalibrieren benutzt wurden, nimmt die Prüfung nicht an. Nach einer neuen Kalibrierung ist eine neue Prüfung nötig.

### Vergleich mit Pro-POVs

Dieselbe Messung lässt sich auf eigene und Pro-Aufnahmen anwenden:

```bash
python -m coach measure-motion mein_match.mp4 pro_pov.mp4 [--events]
```

Für einen fairen Vergleich sollten Auflösung, Bildrate und Tonmischung ähnlich sein. Die App liefert keine vorgefertigten Pro-Grenzwerte. Pro-POVs zeigen oft eine andere Munitionsanzeige oder gar keine; dann bleibt die Schussquote leer.

### Grenzen

- Die Messung braucht synchronen Spielton. Ohne Ton keine Schüsse.
- Die Ziffernerkennung wurde mit allgemeinen Schriftarten trainiert, nicht mit Screenshots aus Valorant. Ob sie dein HUD liest, zeigt `hud-check`.
- Rauch, Blitze und sehr dunkle Szenen ohne Struktur lassen sich nicht messen und erscheinen als „unklar“.
- Am höchsten Punkt eines Sprungs bewegt sich das Bild kaum. Solche Schüsse werden oft nicht als Sprung erkannt.
- Die Tests prüfen die Messung an gerenderten 3D-Szenen mit bekannter Bewegung, Munition und Auflösung. Wie gut sie bei deinen Aufnahmen trifft, zeigen Kalibrierung und Prüfung.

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

- Nimm mit Spielton und Standard-HUD auf (jede Auflösung, auch gestreckt). Killfeed und Ton helfen dem Coach, Schlüsselszenen zu finden. Vermeide Overlays über Minimap und Killfeed.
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

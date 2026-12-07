"""Kommandozeile für Training, Analyse und Web-App."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from coach.config import get_settings


def _bar(frac: float, stage: str) -> None:
    width = 30
    filled = int(width * frac)
    sys.stderr.write(f"\r[{'#' * filled}{'.' * (width - filled)}] {frac * 100:5.1f}%  {stage[:60]:<60}")
    sys.stderr.flush()
    if frac >= 1.0:
        sys.stderr.write("\n")


def _analyzer(mock: bool):
    from coach.pipeline import Analyzer

    settings = get_settings()
    if mock:
        settings = settings.model_copy(update={"llm_backend": "mock"})
    return Analyzer(settings), settings


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    print(f"Valorant Coach AI läuft auf http://{args.host}:{args.port}")
    uvicorn.run("coach.api:create_app", factory=True, host=args.host, port=args.port, reload=args.reload)


def cmd_analyze(args: argparse.Namespace) -> None:
    from coach.report_md import to_markdown

    analyzer, settings = _analyzer(args.mock)
    video = Path(args.video)
    out = Path(args.out) if args.out else settings.data_dir / "cli" / video.stem
    hints = {"map": args.map, "agent": args.agent, "rank": args.rank, "notes": args.notes}
    result = analyzer.analyze(video, out, hints=hints, tone=args.tone, progress=_bar)
    md_path = out / "report.md"
    md_path.write_text(to_markdown(result), encoding="utf-8")
    rep = result["report"]
    print(f"\n{rep['headline']}")
    if rep["overall_score"] is not None:
        print(f"Gesamtwert: {rep['overall_score']}/100 · Niveau: {rep['estimated_level']}")
    print(f"Report: {md_path}\nDaten:  {out / 'result.json'}")


def cmd_measure_motion(args: argparse.Namespace) -> None:
    from coach.video.audio import analyze_audio
    from coach.video.metrics import shot_metrics
    from coach.video.probe import VideoError, probe_video
    from coach.video.shots import load_calibration

    settings = get_settings()
    calibration = load_calibration(settings.calibration_path)
    results = []
    for path in args.videos:
        try:
            info = probe_video(path)
            candidates = analyze_audio(path).shot_candidates(settings.max_shot_candidates) if info.has_audio else []
            metrics = shot_metrics(info, candidates, settings, calibration)
        except VideoError as e:
            raise SystemExit(f"Messung fehlgeschlagen: {e}") from e
        if not args.events:
            metrics.pop("events")
        results.append({"video": str(path), "shots": metrics})
    print(json.dumps(results, ensure_ascii=False, indent=2))


def _labeled_clips(args: argparse.Namespace) -> dict:
    clips = {"still": args.still or [], "moving": args.moving or [],
             "counter_strafe": args.counter_strafe or [], "flick": args.flick or []}
    return {k: v for k, v in clips.items() if v}


def cmd_calibrate(args: argparse.Namespace) -> None:
    from coach.calibration import CalibrationError, calibrate, format_report, save_calibration
    from coach.video.probe import VideoError

    settings = get_settings()
    try:
        result = calibrate(_labeled_clips(args), settings)
    except (CalibrationError, VideoError) as e:
        raise SystemExit(f"Kalibrierung fehlgeschlagen: {e}") from e
    output = args.output or settings.calibration_path
    save_calibration(result, output)
    print(format_report(result))
    print(f"\nGespeichert: {output}")
    if not result["passed"]:
        raise SystemExit(1)


def cmd_validate(args: argparse.Namespace) -> None:
    from coach.calibration import CalibrationError, format_validation, validate
    from coach.video.probe import VideoError

    try:
        validation = validate(_labeled_clips(args), get_settings())
    except (CalibrationError, VideoError) as e:
        raise SystemExit(f"Prüfung fehlgeschlagen: {e}") from e
    print(format_validation(validation))
    if not validation["passed"]:
        raise SystemExit(1)


def cmd_hud_check(args: argparse.Namespace) -> None:
    from coach.calibration import hud_check
    from coach.video.probe import VideoError

    try:
        out, summary = hud_check(args.video, args.time, get_settings(), args.out)
    except VideoError as e:
        raise SystemExit(f"HUD-Check fehlgeschlagen: {e}") from e
    geo = summary["geometry"]
    print(f"Bild mit den Analysebereichen gespeichert: {out}")
    print(f"Spielbild: {geo['content'][2] - geo['content'][0]}×{geo['content'][3] - geo['content'][1]} "
          f"({geo['aspect']}:1){' – schwarze Balken abgeschnitten' if geo['letterboxed'] else ''}")
    print(f"Sichtfeld: {summary['hfov_deg']}° ({summary['sources']['hfov']})")
    print(f"Waffe: {summary['sources']['weapon']}, Munitionsanzeige: {summary['sources']['ammo']} "
          f"({summary['ammo_votes']} Schüsse mit fallender Munition gefunden)")
    value = summary["ammo_value"]
    print(f"Munition bei {args.time:g} s gelesen: {value if value is not None else 'nicht lesbar'}")
    print("Stimmt die Zahl mit dem Bild überein? Sonst kann der Coach deine Schüsse nicht bestätigen.")


def cmd_train(args: argparse.Namespace) -> None:
    from coach.local_model import train_model
    from coach.video.probe import VideoError

    output = args.output or get_settings().local_model_path
    try:
        count = train_model(args.manifest, output)
    except (OSError, ValueError, VideoError) as e:
        raise SystemExit(f"Training fehlgeschlagen: {e}") from e
    print(f"Lokales Modell mit {count} annotierten Szenen gespeichert: {output}")


def cmd_ingest(args: argparse.Namespace) -> None:
    analyzer, _ = _analyzer(args.mock)
    meta = {"player": args.player, "team": args.team, "map": args.map, "agent": args.agent, "event": args.event}
    res = analyzer.ingest_pro(Path(args.video), meta, max_moments=args.max_moments, progress=_bar)
    print(f"{len(res['added'])} Pro-Referenzen gespeichert, {res['skipped']} ohne Lernwert übersprungen.")
    for err in res["errors"]:
        print(f"  Fehler: {err}")


def cmd_pro_list(args: argparse.Namespace) -> None:
    from coach.pro_library import ProLibrary

    lib = ProLibrary(get_settings().pro_dir)
    refs = lib.list()
    if args.json:
        print(json.dumps(refs, ensure_ascii=False, indent=2))
        return
    if not refs:
        print("Pro-Bibliothek ist leer. Füge VODs mit `python -m coach ingest-pro` hinzu.")
    for r in refs:
        a, m = r.get("annotation", {}), r.get("meta", {})
        print(f"{r['id']}  {m.get('player', '?'):<12} {m.get('map', '?'):<9} {m.get('agent', '?'):<9} "
              f"{a.get('situation_type', ''):<16} {a.get('title', '')}")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="python -m coach", description="Valorant Coach AI")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="Web-Oberfläche starten")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(func=cmd_serve)

    m = sub.add_parser("measure-motion", help="Schüsse in Bewegung messen (eigene und Pro-POVs)")
    m.add_argument("videos", type=Path, nargs="+", help="Fertige POV-Aufnahmen")
    m.add_argument("--events", action="store_true", help="Jeden einzelnen Schuss mit ausgeben")
    m.set_defaults(func=cmd_measure_motion)

    c = sub.add_parser("calibrate", help="Schussanalyse mit eigenen Range-Clips kalibrieren")
    c.add_argument("--still", type=Path, nargs="+", help="Clips: stehend geschossen")
    c.add_argument("--moving", type=Path, nargs="+", help="Clips: im Laufen geschossen")
    c.add_argument("--counter-strafe", type=Path, nargs="+", help="Clips: gelaufen, gestoppt, geschossen")
    c.add_argument("--flick", type=Path, nargs="+", help="Clips: stehend, Flick, dann geschossen")
    c.add_argument("--output", type=Path, help="Zieldatei (Standard: data/calibration.json)")
    c.set_defaults(func=cmd_calibrate)

    v = sub.add_parser("validate", help="Kalibrierung mit neuen, separaten Range-Clips prüfen")
    v.add_argument("--still", type=Path, nargs="+", help="NEUE Clips: stehend geschossen")
    v.add_argument("--moving", type=Path, nargs="+", help="NEUE Clips: im Laufen geschossen")
    v.add_argument("--counter-strafe", type=Path, nargs="+", help="NEUE Clips: Counter-Strafe")
    v.add_argument("--flick", type=Path, nargs="+", help="NEUE Clips: Flick, dann Schuss")
    v.set_defaults(func=cmd_validate)

    hc = sub.add_parser("hud-check", help="Bild mit den verwendeten HUD-Bereichen erzeugen")
    hc.add_argument("video", type=Path)
    hc.add_argument("--time", type=float, default=10.0, help="Zeitpunkt in Sekunden")
    hc.add_argument("--out", type=Path, default=Path("hud-check.jpg"))
    hc.set_defaults(func=cmd_hud_check)

    t = sub.add_parser("train", help="Experimentelle Szenenreferenzen aus annotierten VODs erstellen")
    t.add_argument("manifest", type=Path, help="JSON-Datei mit Trainingsszenen")
    t.add_argument("--output", type=Path, help="Modellpfad (Standard: data/valorant-model.json)")
    t.set_defaults(func=cmd_train)

    a = sub.add_parser("analyze", help="Ein Gameplay-Video analysieren")
    a.add_argument("video")
    a.add_argument("--map")
    a.add_argument("--agent")
    a.add_argument("--rank")
    a.add_argument("--notes", help="Worauf soll der Coach besonders achten?")
    a.add_argument("--tone", choices=["direkt", "konstruktiv"], default="direkt")
    a.add_argument("--out", help="Ausgabeordner")
    a.add_argument("--mock", action="store_true", help="Ohne KI (Demo-Platzhalter)")
    a.set_defaults(func=cmd_analyze)

    i = sub.add_parser("ingest-pro", help="Pro-VOD in die Pro-Bibliothek aufnehmen")
    i.add_argument("video")
    i.add_argument("--player")
    i.add_argument("--team")
    i.add_argument("--map")
    i.add_argument("--agent")
    i.add_argument("--event")
    i.add_argument("--max-moments", type=int, default=12)
    i.add_argument("--mock", action="store_true")
    i.set_defaults(func=cmd_ingest)

    lst = sub.add_parser("pro-list", help="Pro-Bibliothek anzeigen")
    lst.add_argument("--json", action="store_true")
    lst.set_defaults(func=cmd_pro_list)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

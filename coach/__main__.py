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
    from coach.video.audio import analyze_audio_engagements
    from coach.video.metrics import shot_motion_metrics
    from coach.video.probe import VideoError, probe_video

    results = []
    for path in args.videos:
        try:
            info = probe_video(path)
            _, onsets = analyze_audio_engagements(path) if info.has_audio else ([], [])
            results.append({"video": str(path), "shot_motion": shot_motion_metrics(info, onsets)})
        except VideoError as e:
            raise SystemExit(f"Messung fehlgeschlagen: {e}") from e
    print(json.dumps(results, ensure_ascii=False, indent=2))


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

    m = sub.add_parser("measure-motion", help="Bildbewegung vor akustischen Schusskandidaten messen")
    m.add_argument("videos", type=Path, nargs="+", help="Fertige POV-Aufnahmen")
    m.set_defaults(func=cmd_measure_motion)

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

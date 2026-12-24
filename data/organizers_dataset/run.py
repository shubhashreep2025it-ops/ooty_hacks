#!/usr/bin/env python3
"""python run.py all            run every stage, then the quality report
python run.py weather        rerun one stage (downloads are cached)
python run.py scenario --start 2024-03-01T06:00Z --hours 6"""
import argparse, sys, traceback
from fireline.common import Ctx
from fireline import boundary, terrain, landcover, fires, weather, vegetation, unify, audit

STAGES = {"boundary": boundary.run, "terrain": terrain.run, "landcover": landcover.run, "fires": fires.run,
          "weather": weather.run, "vegetation": vegetation.run, "unify": unify.run, "audit": audit.run}

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=[*STAGES, "all", "scenario"])
    ap.add_argument("--config", default="config/bandipur.yaml")
    ap.add_argument("--data-dir")
    ap.add_argument("--start"); ap.add_argument("--hours", type=float, default=1)
    a = ap.parse_args(argv)
    ctx = Ctx(a.config, a.data_dir)
    if a.stage == "scenario": return weather.scenario(ctx, a.start, a.hours)
    failed = []
    for name in (STAGES if a.stage == "all" else [a.stage]):
        print(f"== {name}")
        try: STAGES[name](ctx)
        except (Exception, SystemExit) as e:
            if name == "boundary": raise
            traceback.print_exc(limit=1); failed.append(f"{name}: {e}")
    if failed:
        print("\nINCOMPLETE. These stages failed and their data is absent:\n  " + "\n  ".join(failed))
        sys.exit(1)

if __name__ == "__main__": main()

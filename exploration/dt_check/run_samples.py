"""Run dt_check.py on the PhysiCell sample projects (bench tree of the thesis appendix), snapshot cells.

    python run_samples.py ROOT HARNESS WORK      e.g. ~/Documents/Git/bench_projects2/enh
Each project is first run to the simulated time of the benchmark calibration (cells and fields developed),
then its final output is the snapshot of step 3.  Writes WORK/summary.json.
"""
import json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
root, harness, work = Path(sys.argv[1]).expanduser(), sys.argv[2], Path(sys.argv[3]).resolve()
CALIB = HERE.parent / "perf_bench/sample_projects/results/calibration_single_thread.json"
calib = json.loads(CALIB.read_text())
summary = {}
for p in sorted(d for d in root.iterdir() if (d / "PROG").exists()):
    w = work / p.name
    T = calib[p.name]["max_time"]
    r = subprocess.run([sys.executable, str(HERE / "dt_check.py"), str(p), "--harness", harness,
                        "--snapshot-run", str(T), "--work", str(w)], capture_output=True, text=True)
    print(f"== {p.name} (snapshot at {T} min), rc {r.returncode}\n{r.stdout}{r.stderr[-800:]}", flush=True)
    if r.returncode == 0:
        summary[p.name] = json.loads((w / "dt_check.json").read_text())
        summary[p.name]["snapshot_time"] = T
(work / "summary.json").write_text(json.dumps(summary, indent=1))
print("SAMPLESDONE")

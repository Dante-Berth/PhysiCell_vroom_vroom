import os, re, shutil, sys, subprocess
BUILD = "/tmp/claude-12501/-home-disc-a-bertin-Documents-Git-PhysiCell-vroom-vroom/02fad891-cef1-431d-a60b-6d98f711ec3d/scratchpad/build"
RUNS = os.path.dirname(os.path.abspath(__file__)) + "/runs"

def make_run(name, dt, seed, max_time, ic_idx, solver=None):
    d = f"{RUNS}/{name}"
    if os.path.exists(d): shutil.rmtree(d)
    os.makedirs(d + "/config")
    shutil.copy(f"{BUILD}/config/cell_rules.csv", d + "/config/")
    shutil.copy(f"{BUILD}/config/cells_{ic_idx}.csv", d + "/config/")
    x = open(f"{BUILD}/config/PhysiCell_settings.xml").read()
    x = re.sub(r"<dt_diffusion units=\"min\">[^<]*<", f'<dt_diffusion units="min">{dt}<', x)
    x = re.sub(r"<random_seed>[^<]*<", f"<random_seed>{seed}<", x)
    x = re.sub(r"<max_time units=\"min\">[^<]*<", f'<max_time units="min">{max_time}<', x)
    x = re.sub(r"<omp_num_threads>[^<]*<", "<omp_num_threads>1<", x)
    x = re.sub(r"(<full_data>\s*<interval units=\"min\">)[^<]*(</interval>\s*<enable>)[^<]*(<)", r"\g<1>60\g<2>true\g<3>", x)
    x = re.sub(r"(<cell_positions type=\"csv\" enabled=\"true\">\s*<folder>)[^<]*(</folder>\s*<filename>)[^<]*(<)", rf"\g<1>./config\g<2>cells_{ic_idx}.csv\g<3>", x)
    open(d + "/config/PhysiCell_settings.xml", "w").write(x)
    return d

def run(d, solver=None):
    env = dict(os.environ, PHYSICELL_N_EPISODES="1", OMP_NUM_THREADS="1")
    if solver: env["BIOFVM_SOLVER"] = solver
    p = subprocess.run([f"{BUILD}/project", "config/PhysiCell_settings.xml"], cwd=d, env=env, capture_output=True, text=True)
    open(d + "/stdout.txt", "w").write(p.stdout[-5000:] + p.stderr[-2000:])
    return p.returncode

if __name__ == "__main__":
    import time
    name, dt, seed, mt, ic = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    d = make_run(name, dt, seed, mt, ic)
    t = time.time(); rc = run(d); print("rc", rc, "time %.1fs" % (time.time() - t))

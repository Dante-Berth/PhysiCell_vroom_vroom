"""Build the cold-tumor PhysiCell config and initial layout (idea 2, model of idea_research/3_cold_model.md).

Step 1 of the build order: the EXCLUDED phenotype. Cells: tumor, cd8, fibroblast (ring). Substrates: chemokine
(secreted by tumor cells, attracts cd8) and ring_drug (kills fibroblasts through a cell rule).

The config is derived from the vroom master XML (all PhysiCell-required fields are kept), then cell types,
substrates, domain and rules are replaced. Every constant is tagged CHOSEN (no measured source) in CONSTANTS.

usage: python make_config.py WORKTREE OUTNAME [--ring-drug C] [--no-ring] [--seed N] [--max-time T]
  WORKTREE  a checkout of PhysiCell_vroom_vroom (the fork) with the standalone binary `project` built
  OUTNAME   writes WORKTREE/config/cold/OUTNAME.xml, OUTNAME_cells.csv, OUTNAME_rules.csv
"""
import argparse, copy, math, os, random
import xml.etree.ElementTree as ET

# CHOSEN constants (none is measured; BEHAV3D rates are to be fitted later, see 3_cold_model.md section 7)
CONSTANTS = dict(
    domain=500.0, voxel=10.0,            # um; 2D, voxel 10 um (D = 100 um^2/min then gives r = D dt/dx^2 = 0.01 at dt 0.01)
    tumor_radius=100.0, ring_inner=110.0, ring_outer=170.0,   # um
    n_cd8=60, cd8_min_radius=200.0,      # CD8 start outside the ring
    tumor_volume=2494.0, cd8_volume=478.0, fib_volume=1500.0, # um^3 (textbook cell volumes)
    chemokine_D=100.0, chemokine_decay=0.01,                  # decay length sqrt(D/k) = 100 um
    tumor_chemokine_rate=1.0,
    cd8_speed=2.0, cd8_bias=0.8, cd8_chemotaxis=1.0,          # um/min
    cd8_attack_rate=0.001, cd8_damage_rate=1.0, cd8_attack_duration=5.0,
    tumor_cycle_rate=3e-4,                                    # 1/min, same as the lot 6 tumor
    ring_drug_D=100.0, ring_drug_decay=0.001,
    ring_kill_max=0.01, ring_kill_half=0.5, ring_kill_hill=4,  # apoptosis rate of fibroblasts under ring_drug
    kill_max=0.01, kill_half=5.0, kill_hill=2,                 # tumor apoptosis rate vs accumulated damage
    barrier_half=0.5, barrier_hill=4, barrier_floor=0.3,   # floor = residual CD8 speed (um/min) inside the barrier
   
    fib_rate=0.0,                                              # 1/min, fibroblast division (hidden per layout in the reform test)
    cd8_tox_max=0.01, cd8_tox_half=1.2, cd8_tox_hill=4,       # ring_drug raises CD8 apoptosis (0.01 max = 1/100 min)
    fib_contact_half=3.0, fib_contact_hill=4,                 # fibroblast division stops when crowded (contact count)
    fib_adhesion=2.0, fib_repulsion=25.0,
)
C = CONSTANTS
for _kv in filter(None, os.environ.get('COLD_SET', '').split(',')):   # e.g. COLD_SET=ring_outer=170,cd8_min_radius=200
    _k, _v = _kv.split('='); C[_k] = type(C[_k])(float(_v))
NAMES = ["tumor", "cd8", "fibroblast"]
SUBS = ["chemokine", "ring_drug"]


def hex_points(r_in, r_out, spacing, cx, cy):
    pts, row, y = [], 0, -r_out
    while y <= r_out:
        x = -r_out + (spacing / 2 if row % 2 else 0)
        while x <= r_out:
            if r_in <= math.hypot(x, y) <= r_out:
                pts.append((cx + x, cy + y))
            x += spacing
        y += spacing * math.sqrt(3) / 2
        row += 1
    return pts


def layout(seed, ring=True):
    rnd = random.Random(seed)
    cx = cy = C["domain"] / 2
    rows = [(x, y, "tumor") for x, y in hex_points(0, C["tumor_radius"], 17.0, cx, cy)]
    if ring:
        rows += [(x, y, "fibroblast") for x, y in hex_points(C["ring_inner"], C["ring_outer"], 14.0, cx, cy)]
    placed = 0
    while placed < C["n_cd8"]:
        x, y = rnd.uniform(10, C["domain"] - 10), rnd.uniform(10, C["domain"] - 10)
        if math.hypot(x - cx, y - cy) >= C["cd8_min_radius"]:
            rows.append((x, y, "cd8")); placed += 1
    return rows


def set_text(e, path, val):
    n = e.find(path)
    assert n is not None, path
    n.text = str(val)


def rebuild_named(parent, tag, attr, names, value):
    """Replace every <tag attr=name> child of parent by one per name with text value."""
    kids = parent.findall(tag)
    proto = kids[0]
    for k in kids:
        parent.remove(k)
    for n in names:
        k = copy.deepcopy(proto); k.set(attr, n); k.text = str(value); parent.append(k)


def fix_celldef(cd, name, idx):
    cd.set("name", name); cd.set("ID", str(idx))
    ph = cd.find("phenotype")
    ad = ph.find("cycle/standard_asymmetric_division")
    if ad is not None:
        rebuild_named(ad, "asymmetric_division_probability", "name", NAMES, 0)
        for k in ad:
            if k.get("name") == name:
                k.text = "1.0"
    aff = ph.find("mechanics/cell_adhesion_affinities")
    rebuild_named(aff, "cell_adhesion_affinity", "name", NAMES, 0)
    ci = ph.find("cell_interactions")
    for sec, t in (("live_phagocytosis_rates", "phagocytosis_rate"), ("attack_rates", "attack_rate"),
                   ("fusion_rates", "fusion_rate")):
        rebuild_named(ci.find(sec), t, "name", NAMES, 0)
    rebuild_named(ph.find("cell_transformations/transformation_rates"), "transformation_rate", "name", NAMES, 0)
    # substrates in secretion
    sec = ph.find("secretion")
    protos = sec.findall("substrate")
    for k in protos:
        sec.remove(k)
    for s in SUBS:
        k = copy.deepcopy(protos[0]); k.set("name", s)
        for f, v in (("secretion_rate", 0), ("secretion_target", 1), ("uptake_rate", 0), ("net_export_rate", 0)):
            set_text(k, f, v)
        sec.append(k)
    # chemotaxis sensitivities
    mot = ph.find("motility/options")
    cs = mot.find("advanced_chemotaxis/chemotactic_sensitivities")
    protos = cs.findall("chemotactic_sensitivity")
    for k in protos:
        cs.remove(k)
    for s in SUBS:
        k = copy.deepcopy(protos[0]); k.set("substrate", s); k.text = "0"; cs.append(k)
    mot.find("chemotaxis/substrate").text = SUBS[0]
    mot.find("chemotaxis/enabled").text = "false"
    mot.find("advanced_chemotaxis/enabled").text = "false"
    return ph


def set_secretion(ph, sub, rate):
    for k in ph.find("secretion").findall("substrate"):
        if k.get("name") == sub:
            set_text(k, "secretion_rate", rate)


def set_volume(ph, v):
    vol = ph.find("volume")
    set_text(vol, "total", v); set_text(vol, "nuclear", v * 0.2)


def build(src_xml, out_xml, ring_drug, ring, seed, max_time, rows=None, fib_rate=None):   # rows: [(x, y, type)] from gen_layouts.py, else the fixed disc layout
    tree = ET.parse(src_xml); r = tree.getroot()
    # domain and time steps
    d = r.find("domain"); L = C["domain"]
    for k, v in (("x_min", 0), ("x_max", L), ("y_min", 0), ("y_max", L), ("dx", C["voxel"]), ("dy", C["voxel"])):
        set_text(d, k, v)
    ov = r.find("overall")
    set_text(ov, "max_time", max_time); set_text(ov, "dt_diffusion", float(os.environ.get("COLD_DT", 0.01)))
    set_text(ov, "dt_mechanics", 0.1); set_text(ov, "dt_phenotype", 6)
    # substrates
    me = r.find("microenvironment_setup")
    vs = me.findall("variable")
    for v in vs[2:]:
        me.remove(v)
    for i, (v, (n, D, k, ic)) in enumerate(zip(vs[:2], [("chemokine", C["chemokine_D"], C["chemokine_decay"], 0.0),
                                                       ("ring_drug", C["ring_drug_D"], C["ring_drug_decay"], ring_drug)])):
        v.set("name", n); v.set("ID", str(i))
        set_text(v, "physical_parameter_set/diffusion_coefficient", D)
        set_text(v, "physical_parameter_set/decay_rate", k)
        set_text(v, "initial_condition", ic)
        for b in v.findall("Dirichlet_options/boundary_value"):
            b.set("enabled", "False")
        v.find("Dirichlet_boundary_condition").set("enabled", "False")
    # cell types: tumor from the lot 6 tumor, cd8 and fibroblast from the t_cell
    cds = r.find("cell_definitions")
    byname = {c.get("name"): c for c in cds}
    tumor, tcell = byname["tumor"], byname["t_cell"]
    for c in list(cds):
        cds.remove(c)
    fib = copy.deepcopy(tcell); cd8 = copy.deepcopy(tcell)
    for cd, nm, i in ((tumor, "tumor", 0), (cd8, "cd8", 1), (fib, "fibroblast", 2)):
        cds.append(cd)
        ph = fix_celldef(cd, nm, i)
    p = lambda cd: cd.find("phenotype")
    # tumor
    set_volume(p(tumor), C["tumor_volume"]); set_secretion(p(tumor), "chemokine", C["tumor_chemokine_rate"])
    set_text(p(tumor), "cycle/phase_transition_rates/rate", C["tumor_cycle_rate"])
    set_text(p(tumor), "motility/speed", 0.0)
    # cd8: moves up the chemokine gradient, attacks tumor cells in contact
    set_volume(p(cd8), C["cd8_volume"])
    set_text(p(cd8), "motility/speed", C["cd8_speed"]); set_text(p(cd8), "motility/migration_bias", C["cd8_bias"])
    set_text(p(cd8), "motility/persistence_time", 5)
    set_text(p(cd8), "motility/options/advanced_chemotaxis/enabled", "true")
    for k in p(cd8).findall("motility/options/advanced_chemotaxis/chemotactic_sensitivities/chemotactic_sensitivity"):
        if k.get("substrate") == "chemokine":
            k.text = str(C["cd8_chemotaxis"])
    ci = p(cd8).find("cell_interactions")
    for k in ci.findall("attack_rates/attack_rate"):
        if k.get("name") == "tumor":
            k.text = str(C["cd8_attack_rate"])
    set_text(ci, "attack_damage_rate", C["cd8_damage_rate"]); set_text(ci, "attack_duration", C["cd8_attack_duration"])
    set_text(p(cd8), "cycle/phase_transition_rates/rate", 0)
    # fibroblast: static wall, sticky and hard
    set_volume(p(fib), C["fib_volume"]); set_text(p(fib), "motility/speed", 0.0)
    set_text(p(fib), "cycle/phase_transition_rates/rate", C["fib_rate"] if fib_rate is None else fib_rate)
    set_text(p(fib), "mechanics/cell_cell_adhesion_strength", C["fib_adhesion"])
    set_text(p(fib), "mechanics/cell_cell_repulsion_strength", C["fib_repulsion"])
    for k in p(fib).findall("mechanics/cell_adhesion_affinities/cell_adhesion_affinity"):
        k.text = "1.0" if k.get("name") == "fibroblast" else "0.2"
    set_text(p(cd8), "mechanics/cell_cell_repulsion_strength", 10.0)
    # rules, layout, folders
    base = os.path.splitext(out_xml)[0]
    rules = base + "_rules.csv"
    with open(rules, "w") as f:   # CBHG: cell, signal, direction, behavior, saturation, half_max, hill, applies_to_dead
        # CD8 damage on tumor cells becomes death only through this rule (PhysiCell accumulates `damage` and does nothing else)
        f.write(f"tumor,damage,increases,apoptosis,{C['kill_max']},{C['kill_half']},{C['kill_hill']},0\n")
        # stromal barrier: contact with a fibroblast stops a CD8 (the physical ring alone did not block them, gate 1 run 1)
        f.write(f"cd8,contact with fibroblast,decreases,migration speed,{C['barrier_floor']},{C['barrier_half']},{C['barrier_hill']},0\n")
        f.write(f"fibroblast,contact with fibroblast,decreases,cycle entry,0,{C['fib_contact_half']},{C['fib_contact_hill']},0\n")
        if C['cd8_tox_max'] > 0: f.write(f"cd8,ring_drug,increases,apoptosis,{C['cd8_tox_max']},{C['cd8_tox_half']},{C['cd8_tox_hill']},0\n")
        f.write(f"fibroblast,ring_drug,increases,apoptosis,{C['ring_kill_max']},{C['ring_kill_half']},{C['ring_kill_hill']},0\n")
    rs = r.find("cell_rules/rulesets/ruleset")
    set_text(rs, "folder", os.path.dirname(rules)); set_text(rs, "filename", os.path.basename(rules))
    cells = base + "_cells.csv"
    with open(cells, "w") as f:
        f.write("x,y,z,type\n")
        for x, y, t in (rows if rows is not None else layout(seed, ring)):
            f.write(f"{x:.4f},{y:.4f},0.0000,{t}\n")
    ic = r.find("initial_conditions/cell_positions")
    set_text(ic, "folder", os.path.dirname(cells)); set_text(ic, "filename", os.path.basename(cells))
    sv = r.find("save")
    set_text(sv, "folder", "output/cold"); set_text(sv, "full_data/interval", 120); set_text(sv, "full_data/enable", "true")
    set_text(sv, "SVG/interval", 120); set_text(sv, "SVG/enable", "true")
    sv.find("SVG/plot_substrate").set("enabled", "false")
    set_text(r.find("parallel"), "omp_num_threads", 1)
    set_text(r.find("options"), "random_seed", seed)
    up = r.find("user_parameters")
    set_text(up, "number_of_cells", 0)
    tree.write(out_xml)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("worktree"); ap.add_argument("name")
    ap.add_argument("--ring-drug", type=float, default=0.0)
    ap.add_argument("--no-ring", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-time", type=float, default=2880.0)
    a = ap.parse_args()
    out = os.path.join(a.worktree, "config", "cold"); os.makedirs(out, exist_ok=True)
    build(os.path.join(a.worktree, "config", "PhysiCell_settings.xml"), os.path.join(out, a.name + ".xml"),
          a.ring_drug, not a.no_ring, a.seed, a.max_time)
    print("wrote", os.path.join(out, a.name + ".xml"))

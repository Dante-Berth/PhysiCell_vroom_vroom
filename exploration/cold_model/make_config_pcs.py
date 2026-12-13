"""Cold-tumor config built with the physicell-settings library (marcorusc/PhysiCell_Settings), not by editing the vroom XML.
Same constants, layout and rules as make_config.py (imported). usage: python make_config_pcs.py OUT.xml [ring_drug] [ring 0/1] [seed] [max_time]
Needs the library: pip install physicell-settings (own venv)."""
import os, sys
import make_config as mc
from physicell_config import PhysiCellConfig
C = mc.C

def build(out_xml, ring_drug, ring, seed, max_time):
    c = PhysiCellConfig(); L = C["domain"]
    c.domain.set_bounds(0, L, 0, L, -10, 10); c.domain.set_mesh(C["voxel"], C["voxel"], 20); c.domain.set_2D(True)
    c.options.set_max_time(max_time); c.options.set_time_steps(dt_diffusion=float(os.environ.get("COLD_DT", 0.01)), dt_mechanics=0.1, dt_phenotype=6)
    c.options.set_random_seed(seed); c.options.set_parallel_threads(1)
    c.substrates.add_substrate("chemokine", C["chemokine_D"], C["chemokine_decay"], 0.0)
    c.substrates.add_substrate("ring_drug", C["ring_drug_D"], C["ring_drug_decay"], ring_drug)
    ct = c.cell_types
    for n in mc.NAMES:
        ct.add_cell_type(n)
        ct.set_cycle_model(n, "live"); ct.set_death_rate(n, "apoptosis", 1e-6 if n == "tumor" else 0.0)   # master XML values
        ct.set_cycle_transition_rate(n, 0, 0, C["tumor_cycle_rate"] if n == "tumor" else 0.0)
        ct.set_volume_parameters(n, total=C[{"tumor": "tumor_volume", "cd8": "cd8_volume", "fibroblast": "fib_volume"}[n]])
    ct.set_motility("tumor", speed=0.0)
    ct.add_secretion("tumor", "chemokine", C["tumor_chemokine_rate"])
    ct.set_motility("cd8", speed=C["cd8_speed"], persistence_time=5, migration_bias=C["cd8_bias"], enabled=True)
    ct.set_advanced_chemotaxis("cd8", {"chemokine": C["cd8_chemotaxis"], "ring_drug": 0.0})
    ct.set_attack_rate("cd8", "tumor", C["cd8_attack_rate"]); ct.set_attack_parameters("cd8", damage_rate=C["cd8_damage_rate"], duration=C["cd8_attack_duration"])
    ct.set_motility("fibroblast", speed=0.0)
    ct.set_mechanics_parameters("fibroblast", cell_cell_adhesion_strength=C["fib_adhesion"], cell_cell_repulsion_strength=C["fib_repulsion"])
    ct.set_mechanics_parameters("cd8", cell_cell_repulsion_strength=10.0)
    ct.set_cell_adhesion_affinities("fibroblast", {"tumor": 0.2, "cd8": 0.2, "fibroblast": 1.0})
    c.cell_rules.update_context_from_config(c)
    base = os.path.splitext(out_xml)[0]; rules, cells = base + "_rules.csv", base + "_cells.csv"
    c.cell_rules.add_rule("tumor", "damage", "increases", "apoptosis", C["kill_max"], C["kill_half"], C["kill_hill"], 0)
    c.cell_rules.add_rule("cd8", "contact with fibroblast", "decreases", "migration speed", 0, C["barrier_half"], C["barrier_hill"], 0)
    c.cell_rules.add_rule("fibroblast", "ring_drug", "increases", "apoptosis", C["ring_kill_max"], C["ring_kill_half"], C["ring_kill_hill"], 0)
    print("validate_rules:", c.cell_rules.validate_rules())
    c.cell_rules.generate_csv(rules)
    c.cell_rules.add_ruleset("cold", os.path.dirname(rules), os.path.basename(rules), True)   # the library leaves its default ruleset disabled
    with open(cells, "w") as f:
        f.write("x,y,z,type\n")
        for x, y, t in mc.layout(seed, ring): f.write(f"{x:.4f},{y:.4f},0.0000,{t}\n")
    c.set_number_of_cells(0)
    c.initial_conditions.add_csv_file(os.path.basename(cells), os.path.dirname(cells), enabled=True)
    c.save_options.set_output_folder("output/cold"); c.save_options.set_svg_options(interval=120)
    print("validate:", c.validate())
    c.save_xml(out_xml)

if __name__ == "__main__":
    a = sys.argv; build(a[1], float(a[2]) if len(a) > 2 else 0.0, (a[3] != "0") if len(a) > 3 else True,
                        int(a[4]) if len(a) > 4 else 1, float(a[5]) if len(a) > 5 else 2880)

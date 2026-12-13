////////
// title: PhyiCell/main.cpp
//
// language: C/C++
// date: 2015-2025
// license: BSD-3-Clause
// author: Paul Macklin
// modification: Elmar Bucher, Alexandre Bertin
// original source code: https://github.com/MathCancer/PhysiCell
// modified source code: https://github.com/elmbeech/physicellembedding
// modified source code: https://github.com/Dante-Berth/PhysiGym
//
// description:
//   for the physicell embedding the content of this regular main.cpp
//   was ported to the custom_modules/extending/physicellmodule.cpp file.
//   this main.cpp was kept, to be still able to run the model the classic way,
//   although slightly adapted to be compatible with physicellmodule.cpp.
////////


// load standard library
#include <stdbool.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <sys/stat.h>

// loade PhysiCell library
#include "./core/PhysiCell.h"
#include "./modules/PhysiCell_standard_modules.h"
#include "./custom_modules/custom.h"

// load namespace
using namespace BioFVM;
using namespace PhysiCell;


// main function
int main(int argc, char* argv[]) {

    ////////////////////////
    // EPISODE LOOP BEGIN //
    ////////////////////////

    // Number of episodes this invocation runs. Historically hard-coded to 4, which
    // is what the physigym-era harness wanted. A standalone scenario sweep runs one
    // parameter point per process and threw away 3/4 of its compute, so the bound is
    // now overridable. Default unchanged, so every existing caller behaves as before.
    int n_episodes = 4;
    if (const char* s_ep = std::getenv("PHYSICELL_N_EPISODES")) {
        int v = std::atoi(s_ep);
        if (v > 0) { n_episodes = v; }
    }

    for (int i_episode = 0; i_episode < n_episodes; i_episode++) {

        ///////////
        // start //
        ///////////

        std::cout << "\nrun episode: " << i_episode << " !" << std::endl;

        // variables
        char filename[1024];
        std::ofstream report_file;
        std::vector<std::string> (*cell_coloring_function)(Cell*) = my_coloring_function;  // set a pathology coloring function
        std::string (*substrate_coloring_function)(double, double, double) = paint_by_density_percentage;

        // generate output folder name
        std::string s_episode = std::to_string(i_episode);
        std::string folder = "output/episode" + s_episode.insert(0, 8 - s_episode.length(), '0');

        // handle settings file
        const char* settingxml = "config/PhysiCell_settings.xml";
        if (argc > 1) { settingxml = argv[1]; };

        // reset global variables
        std::cout << "(re)set global variables ..." << std::endl;
        PhysiCell_globals = PhysiCell_Globals();

        // time setup
        std::string time_units = "min";

        // densities and cell types can only be defined in the first episode
        // and have to be reloaded in all following episodes!
        if (i_episode == 0) {
            // load xml file
            std::cout << "load setting xml " << settingxml << " ..." << std::endl;
            bool XML_status = false;
            XML_status = load_PhysiCell_config_file(settingxml);
            //PhysiCell_settings.max_time = 1440 + (std::rand() % (10080 - 1440 + 1));
            //PhysiCell_settings.max_time = 1440;
            PhysiCell_settings.folder = folder;
            create_output_directory(PhysiCell_settings.folder);

            // OpenMP setup
            omp_set_num_threads(PhysiCell_settings.omp_num_threads);

            // setup microenviroment and mechanics voxel size and match the data structure to BioFVM
            std::cout << "set densities ..." << std::endl;
            setup_microenvironment();  // modify this in the custom code
            double mechanics_voxel_size = mechanics_voxel_size_setting();
            Cell_Container* cell_container = create_cell_container_for_microenvironment(microenvironment, mechanics_voxel_size);

            // load cell type definition and setup tisse
            std::cout << "load cell type definition and setup tissue ..." << std::endl;
            create_cell_types();  // modify this in the custom code
            setup_tissue();  // modify this in the custom code

            // set MultiCellDS save options
            set_save_biofvm_mesh_as_matlab(true);
            set_save_biofvm_data_as_matlab(true);
            set_save_biofvm_cell_data(true);
            set_save_biofvm_cell_data_as_custom_matlab(true);

        } else {
            // load xml file
            std::cout << "load setting xml " << settingxml << " ..." << std::endl;
            bool XML_status = false;
            XML_status = read_PhysiCell_config_file(settingxml);
            if (XML_status) { PhysiCell_settings.read_from_pugixml(); }
            if (!XML_status) { exit(-1); }
            //PhysiCell_settings.max_time = 1440 + (std::rand() % (10080 - 1440 + 1));
            //PhysiCell_settings.max_time = 1440;
            PhysiCell_settings.folder = folder;
            create_output_directory(PhysiCell_settings.folder);

            // OpenMP setup
            omp_set_num_threads(PhysiCell_settings.omp_num_threads);

            // reset cells
            std::cout << "reset cells ..." << std::endl;
            for (Cell* pCell: (*all_cells)) {
                pCell->lyse_cell();
                pCell->die();
            }
            BioFVM::reset_max_basic_agent_ID();

            // reset mesh0
            std::cout << "reset mesh0 ..." << std::endl;
            BioFVM::reset_BioFVM_substrates_initialized_in_dom();

            // reset microenvironment and mechanics voxel size and match the data structure to BioFVM
            std::cout << "reset densities ..." << std::endl;
            set_microenvironment_initial_condition();
            microenvironment.display_information(std::cout);
            double mechanics_voxel_size = mechanics_voxel_size_setting();
            Cell_Container* cell_container = create_cell_container_for_microenvironment(microenvironment, mechanics_voxel_size);

            // reset tissue
            std::cout << "reset tissue ..." << std::endl;
            display_cell_definitions(std::cout);
            setup_tissue();  // modify this in the custom code

            // MultiCellDS save options
            // have only to be set once per runtime
        }

        // copy config file to output directory
        char copy_command [1024];
        sprintf(copy_command, "cp %s %s", settingxml, PhysiCell_settings.folder.c_str());
        system(copy_command);

        // save initial data simulation snapshot
        sprintf(filename, "%s/initial", PhysiCell_settings.folder.c_str());
        save_PhysiCell_to_MultiCellDS_v2(filename, microenvironment, PhysiCell_globals.current_time);

        // save data simulation snapshot output00000000
        if (PhysiCell_settings.enable_full_saves == true) {
            sprintf(filename, "%s/output%08u", PhysiCell_settings.folder.c_str(), PhysiCell_globals.full_output_index);
            save_PhysiCell_to_MultiCellDS_v2(filename, microenvironment, PhysiCell_globals.current_time);
        }

        // save initial svg cross section through z = 0 and legend
        PhysiCell_SVG_options.length_bar = 200;  // set cross section length bar to 200 microns

        sprintf(filename, "%s/legend.svg", PhysiCell_settings.folder.c_str());
        create_plot_legend(filename, cell_coloring_function);

        sprintf(filename, "%s/initial.svg", PhysiCell_settings.folder.c_str());
        SVG_plot(filename, microenvironment, 0.0, PhysiCell_globals.current_time, cell_coloring_function, substrate_coloring_function);

        // save svg cross section snapshot00000000
        if (PhysiCell_settings.enable_SVG_saves == true) {
            sprintf(filename, "%s/snapshot%08u.svg", PhysiCell_settings.folder.c_str(), PhysiCell_globals.SVG_output_index);
            SVG_plot(filename, microenvironment, 0.0, PhysiCell_globals.current_time, cell_coloring_function, substrate_coloring_function);
        }

        // save legacy simulation report
        if (PhysiCell_settings.enable_legacy_saves == true) {
            sprintf(filename, "%s/simulation_report.txt", PhysiCell_settings.folder.c_str());
            report_file.open(filename);  // create the data log file
            report_file << "simulated time\tnum cells\tnum division\tnum death\twall time" << std::endl;
            log_output(PhysiCell_globals.current_time, PhysiCell_globals.full_output_index, microenvironment, report_file);  // output00000000
        }

        // standard output
        display_citations();
        display_simulation_status(std::cout);  // output00000000

        // set the performance timers
        BioFVM::RUNTIME_TIC();
        BioFVM::TIC();


        //////////
        // step //
        //////////

        // main loop
        try {
            // set time variables
            double custom_dt = 60; // min
            double custom_countdown = custom_dt;
            double phenotype_countdown = phenotype_dt;
            double mechanics_countdown = mechanics_dt;
            double mcds_countdown = PhysiCell_settings.full_save_interval;
            double svg_countdown = PhysiCell_settings.SVG_save_interval;

            // cold-model dosing schedule: COLD_PULSES="t:v,t:v" sets ring_drug to v in every voxel at time t (min)
            std::vector<std::pair<double,double>> pulses;
            if (const char* pe = std::getenv("COLD_PULSES")) {
                std::string ps(pe); size_t p0 = 0;
                while (p0 < ps.size()) {
                    size_t p1 = ps.find(',', p0); if (p1 == std::string::npos) p1 = ps.size();
                    std::string tok = ps.substr(p0, p1 - p0); size_t c = tok.find(':');
                    if (c != std::string::npos) pulses.push_back({std::atof(tok.substr(0, c).c_str()), std::atof(tok.substr(c + 1).c_str())});
                    p0 = p1 + 1;
                }
            }
            size_t next_pulse = 0;
            // feedback controller: COLD_CTRL="period,fib_threshold,value": every `period` min, if the living fibroblasts exceed the threshold, set ring_drug to value
            double ctrl_period = 0, ctrl_thr = 0, ctrl_val = 0, ctrl_next = 0;
            if (const char* ce = std::getenv("COLD_CTRL")) { if (std::sscanf(ce, "%lf,%lf,%lf", &ctrl_period, &ctrl_thr, &ctrl_val) != 3) ctrl_period = 0; }
            double drug_integral = 0.0; // sum over steps of (mean ring_drug) * dt, in conc*min; written at the end to cost.txt
            // run diffusion time step paced main loop
            bool step = true;
            while (step) {

                // max time reached?
                if (PhysiCell_globals.current_time > PhysiCell_settings.max_time) {
                    step = false;
                    { FILE* cf = std::fopen("cost.txt", "w"); if (cf) { std::fprintf(cf, "%.6f\n", drug_integral); std::fclose(cf); } }
                }

                // on custom time step
                if (custom_countdown < 0.5 * diffusion_dt) {
                    custom_countdown += custom_dt;

                    // Put custom time scale code here!
                    //std::cout << "processing custom time step block ... " << std::endl;
                    // Custom add ons could potentially go here.
                }

                // on phenotype time step
                if (phenotype_countdown < 0.5 * diffusion_dt) {
                    phenotype_countdown += phenotype_dt;

                    // Put phenotype time scale code here!
                    //std::cout << "processing phenotype time step observation block ... " << std::endl;
                }

                // on mechanics time step
                if (mechanics_countdown < 0.5 * diffusion_dt) {
                    mechanics_countdown += mechanics_dt;

                    // Put mechanics time scale code here!
                    //std::cout << "processing mechanic time step observation block ... " << std::endl;
                }

                // on diffusion time step
                // Put diffusion time scale code here!
                //std::cout << "processing diffusion time step observation block ... " << std::endl << std::endl;

                while (next_pulse < pulses.size() && PhysiCell_globals.current_time >= pulses[next_pulse].first) {
                    int di = microenvironment.find_density_index("ring_drug");
                    if (di >= 0) for (unsigned int vi = 0; vi < microenvironment.number_of_voxels(); vi++) microenvironment.density_vector(vi)[di] = pulses[next_pulse].second;
                    next_pulse++;
                }
                if (ctrl_period > 0 && PhysiCell_globals.current_time >= ctrl_next) {
                    ctrl_next += ctrl_period; int nf = 0;
                    for (Cell* pc : (*all_cells)) if (pc->type_name == "fibroblast" && !pc->phenotype.death.dead) nf++;
                    int di = microenvironment.find_density_index("ring_drug");
                    if (nf > ctrl_thr && di >= 0) for (unsigned int vi = 0; vi < microenvironment.number_of_voxels(); vi++) microenvironment.density_vector(vi)[di] = ctrl_val;
                }
                { int di = microenvironment.find_density_index("ring_drug"); if (di >= 0) { double sm = 0; unsigned int nv = microenvironment.number_of_voxels();
                    for (unsigned int vi = 0; vi < nv; vi++) sm += microenvironment.density_vector(vi)[di]; drug_integral += (sm / nv) * diffusion_dt; } }
                // run microenvironment
                microenvironment.simulate_diffusion_decay(diffusion_dt);

                // run PhysiCell
                ((Cell_Container *)microenvironment.agent_container)->update_all_cells (PhysiCell_globals.current_time);

                // update time
                custom_countdown -= diffusion_dt;
                phenotype_countdown -= diffusion_dt;
                mechanics_countdown -= diffusion_dt;
                mcds_countdown -= diffusion_dt;
                svg_countdown -= diffusion_dt;
                PhysiCell_globals.current_time += diffusion_dt;

                // save data if it's time.
                if (mcds_countdown < 0.5 * diffusion_dt) {
                    mcds_countdown += PhysiCell_settings.full_save_interval;
                    PhysiCell_globals.full_output_index++;

                    display_simulation_status(std::cout);

                    // save data simulation snapshot
                    if (PhysiCell_settings.enable_full_saves == true) {
                        sprintf(filename, "%s/output%08u", PhysiCell_settings.folder.c_str(), PhysiCell_globals.full_output_index);
                        save_PhysiCell_to_MultiCellDS_v2(filename, microenvironment, PhysiCell_globals.current_time);
                    }

                    // save legacy simulation report
                    if (PhysiCell_settings.enable_legacy_saves == true) {
                        log_output(PhysiCell_globals.current_time, PhysiCell_globals.full_output_index, microenvironment, report_file);
                    }
                }

                // save svg plot if it's time
                if ((PhysiCell_settings.enable_SVG_saves == true) and (svg_countdown < 0.5 * diffusion_dt)) {
                    svg_countdown += PhysiCell_settings.SVG_save_interval;
                    PhysiCell_globals.SVG_output_index++;

                    // save final svg cross section
                    sprintf(filename, "%s/snapshot%08u.svg", PhysiCell_settings.folder.c_str(), PhysiCell_globals.SVG_output_index);
                    SVG_plot(filename, microenvironment, 0.0, PhysiCell_globals.current_time, cell_coloring_function, substrate_coloring_function);
                }
            }

        } catch (const std::exception& e) {  // reference to the base of a polymorphic object
            std::cout << e.what();  // information from length_error printed
        }

        //////////
        // stop //
        //////////

        // save final data simulation snapshot
        sprintf(filename, "%s/final", PhysiCell_settings.folder.c_str());
        save_PhysiCell_to_MultiCellDS_v2(filename, microenvironment, PhysiCell_globals.current_time);

        // save final svg cross section
        sprintf(filename, "%s/final.svg", PhysiCell_settings.folder.c_str());
        SVG_plot(filename, microenvironment, 0.0, PhysiCell_globals.current_time, cell_coloring_function, substrate_coloring_function);

        // timer
        std::cout << std::endl << "Total simulation runtime: " << std::endl;
        BioFVM::display_stopwatch_value(std::cout, BioFVM::runtime_stopwatch_value());
        std::cout << std::endl;

        // save legacy simulation report
        if (PhysiCell_settings.enable_legacy_saves == true) {
            log_output(PhysiCell_globals.current_time, PhysiCell_globals.full_output_index, microenvironment, report_file);
            report_file.close();
        }


    //////////////////////
    // EPISODE LOOP END //
    //////////////////////

    }

    // going home
    return 0;
}

import yaml
import matplotlib.pyplot as plt
import astropy.units as u
import numpy as np 
import os
import time
import argparse

from astropy.table import vstack
from gammapy.modeling.models import CompoundSpectralModel
from src.plt_params import set_rc_params
from src.Gammapy_Fitting_Models import Fit_SED, Load_SED_Data

set_rc_params()

start = time.time()

config_dir = '/home/alab_student/Tim/Projects/MeV_Blazars/Scripts/Configs/'

parser = argparse.ArgumentParser(description="Run script with YAML config")
parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
args = parser.parse_args()

with open(args.config, 'r') as f:
    config = yaml.safe_load(f)

FSRQ_plot_out_dir = config['out_dir'] + config['fsrq_out']
os.makedirs(FSRQ_plot_out_dir, exist_ok=True)

BLL_plot_out_dir = config['out_dir'] + config['bll_out']
os.makedirs(BLL_plot_out_dir, exist_ok=True)

BCU_plot_out_dir = config['out_dir'] + config['bcu_out']
os.makedirs(BCU_plot_out_dir, exist_ok=True)

Datasets1 = config['Datasets_Component1']

SED_Data, fluxpoints_table_stack, source_info_list = Load_SED_Data(config, Datasets1)

for t in fluxpoints_table_stack:
    t.sort('e_ref')
    
Datasets2 = config['Datasets_Component2']

if Datasets2 != None:
    SED_Data2, fluxpoints_table_stack2, source_info_list2 = Load_SED_Data(config, Datasets2)
    
    for t in fluxpoints_table_stack2:
        t.sort('e_ref')
        
    fluxpoints_table_stack = list(zip(fluxpoints_table_stack, fluxpoints_table_stack2))

Fit_params_table_stack = []

for i in range(len(fluxpoints_table_stack)):
    source_info = {'Names': source_info_list['Names'][i], 'Class': source_info_list['Class'][i], 'SED_Class': source_info_list['SED_Class'][i]}
    
    if source_info_list['Names'][i] == '3C 273':

        model, fit_params_table = Fit_SED(config=config, source_info=source_info, fluxpoints_table=fluxpoints_table_stack[i])
        Fit_params_table_stack.append(fit_params_table)

        plt.title(f"{source_info_list['Names'][i]} ({source_info_list['Class'][i].upper()}, {source_info_list['SED_Class'][i]})", fontsize=14)
        
        ax = plt.subplot()
        kwargs = {"ax": ax, "sed_type": "e2dnde"}
        ax.yaxis.set_units(u.erg / (u.cm**2 * u.s))

        energy_bounds = [1e-2, 0.5e6] * u.Unit(config['columns']['energy_units'])
        model.plot(energy_bounds=energy_bounds, color="k", **kwargs)
        model.plot_error(energy_bounds=energy_bounds, **kwargs)
        ax.set_xlim(energy_bounds)
        
        if isinstance(model, CompoundSpectralModel):
            model.model1.plot(energy_bounds=energy_bounds, color="k", ls="--", lw=0.8, **kwargs)
            model.model2.plot(energy_bounds=energy_bounds, color="k", ls="--", lw=0.8, **kwargs)
        
        for d in range(len(SED_Data['Energy'])):
            data_mask = np.array(SED_Data['mask'][i][d])
            
            if data_mask != False:
                data_energy_bands = np.array(SED_Data['Energy'][d][i])
                data_energy_band_err = [np.array(SED_Data['Energy_Err'][d][i][0]), np.array(SED_Data['Energy_Err'][d][i][1])]
                data_flux_bands = np.array(SED_Data['Flux'][d][i]) * 1.602176634e-6
                data_flux_band_err = [np.array(SED_Data['Flux_Err'][d][i][0]) * 1.602176634e-6, np.array(SED_Data['Flux_Err'][d][i][1]) * 1.602176634e-6]
                data_ul = np.array(SED_Data['is_ul'][d][i])
            
                plt.errorbar(data_energy_bands[~data_ul], data_flux_bands[~data_ul], xerr=[data_energy_band_err[0][~data_ul],data_energy_band_err[1][~data_ul]], yerr=[data_flux_band_err[0][~data_ul],data_flux_band_err[1][~data_ul]],
                            fmt='o', markersize=4, label = config['Dataset_Component1_Names'][d], color = config['Dataset_Component1_Colors'][d])
                plt.errorbar(data_energy_bands[data_ul], data_flux_bands[data_ul] + 2* data_flux_band_err[1][data_ul], xerr=[data_energy_band_err[0][data_ul],data_energy_band_err[1][data_ul]], yerr=0.5*data_flux_band_err[1][data_ul], markersize=4, fmt = 'none', color = config['Dataset_Component1_Colors'][d], uplims=True)
                
        if Datasets2 != None:
            for d in range(len(SED_Data2['Energy'])):
                data_mask = np.array(SED_Data2['mask'][i][d])
                
                if data_mask != False:
                    data_energy_bands = np.array(SED_Data2['Energy'][d][i])
                    data_energy_band_err = [np.array(SED_Data2['Energy_Err'][d][i][0]), np.array(SED_Data2['Energy_Err'][d][i][1])]
                    data_flux_bands = np.array(SED_Data2['Flux'][d][i]) * 1.602176634e-6
                    data_flux_band_err = [np.array(SED_Data2['Flux_Err'][d][i][0]) * 1.602176634e-6, np.array(SED_Data2['Flux_Err'][d][i][1]) * 1.602176634e-6]
                    data_ul = np.array(SED_Data2['is_ul'][d][i])
                
                    plt.errorbar(data_energy_bands[~data_ul], data_flux_bands[~data_ul], xerr=[data_energy_band_err[0][~data_ul],data_energy_band_err[1][~data_ul]], yerr=[data_flux_band_err[0][~data_ul],data_flux_band_err[1][~data_ul]],
                                fmt='o', markersize=4, label = config['Dataset_Component2_Names'][d], color = config['Dataset_Component2_Colors'][d])
                    plt.errorbar(data_energy_bands[data_ul], data_flux_bands[data_ul] + 2* data_flux_band_err[1][data_ul], xerr=[data_energy_band_err[0][data_ul],data_energy_band_err[1][data_ul]], yerr=0.5*data_flux_band_err[1][data_ul], markersize=4, fmt = 'none', color = config['Dataset_Component2_Colors'][d], uplims=True)
            
        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel(f"Energy ({config['columns']['energy_units']})", fontsize=16)
        plt.ylabel(r"$\mathrm{E^2 \frac{dN}{dE}}$" + r" [$\mathrm{erg/cm^{2}/s}$]", fontsize=16)
        handles, labels = plt.gca().get_legend_handles_labels()
        plt.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.17, 0.001), ncol=1, frameon=False, reverse=False, columnspacing=0.5, handletextpad=0.5)
        plt.tick_params(axis='both', labelsize=14)
        plt.ylim(.2e-13, 5e-10)
        
        plot_out_dir = config['out_dir'] + config[f"{source_info['Class'].lower()}_out"]
        
        os.makedirs(plot_out_dir + 'pdf_plots/', exist_ok=True)
        plt.savefig(plot_out_dir + 'pdf_plots/' + source_info_list['Names'][i] + '.pdf', bbox_inches='tight', dpi=300)
        os.makedirs(plot_out_dir + 'png_plots/', exist_ok=True)
        plt.savefig(plot_out_dir + 'png_plots/' + source_info_list['Names'][i] +  '.png', bbox_inches='tight', dpi=300)
        plt.close()

Output = vstack(Fit_params_table_stack)

Output.write(config['out_dir'] + config['out_file_name'], overwrite=True)

end = time.time()
print(f"Run time: {end - start:.2f} seconds")
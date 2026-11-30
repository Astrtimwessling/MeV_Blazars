from astropy.table import Table
from src.plt_params import set_rc_params

import numpy as np
import matplotlib.pyplot as plt

catalog_dir = "/home/alab_student/Tim/Projects/MeV_Blazars/Data/"
outdir = '/home/alab_student/Tim/Projects/MeV_Blazars/Outputs/N_S_Plots'

# Extract N(>S) results for each luminosity function model.

Luminosity_Function_N_S_Results = Table.read(catalog_dir + 'N_S_LF_Output.fits')

N_S_Rajguru = [Luminosity_Function_N_S_Results.columns[i].tolist() for i in [10,11,12,13,14,15,16,17,18]]
N_S_Marcotulli = [Luminosity_Function_N_S_Results.columns[i].tolist() for i in [19,20,21,22,23,24,25,26,27]]
N_S_Ajello = [Luminosity_Function_N_S_Results.columns[i+9].tolist() for i in [28,29,30,31,32,33,34,35,36]]
N_S_Toda = [Luminosity_Function_N_S_Results.columns[i].tolist() for i in [1,2,3,4,5,6,7,8,9]]

Sensitivity_List = Luminosity_Function_N_S_Results['Sensitivity'].tolist()

# Extract N(>S) results from SED modeling of cross-matched sources.

MeV_Blazar_Catalog_SED_Fits = Table.read(catalog_dir + "MeV_Blazar_Catalog_v2_SED_Fits.fits")
Mask = (MeV_Blazar_Catalog_SED_Fits['MeV_Model'] != 'SBPL' ) & (MeV_Blazar_Catalog_SED_Fits['MeV_Model'] != 'None')
MeV_Blazar_Catalog_SED_Fits = MeV_Blazar_Catalog_SED_Fits[Mask]

Blazar_Classes = MeV_Blazar_Catalog_SED_Fits['Fermi_Type'].tolist()

MeV_Estimated_Fluxes = [list(x) for x in MeV_Blazar_Catalog_SED_Fits['MeV_Flux_Estimates'].tolist()]
MeV_Estimated_Fluxes_Errs = [list(x) for x in MeV_Blazar_Catalog_SED_Fits['MeV_Flux_Estimates_Err'].tolist()]

MeV_Flux_Estimates_By_Band = list(zip(*MeV_Estimated_Fluxes))
MeV_Flux_Estimates_By_Band_Err = list(zip(*MeV_Estimated_Fluxes_Errs))

FSRQ_Flux_Estimates = list(zip(*[MeV_Estimated_Fluxes[i] for i in range(len(MeV_Estimated_Fluxes)) if Blazar_Classes[i].upper() == 'FSRQ']))
BLL_Flux_Estimates = list(zip(*[MeV_Estimated_Fluxes[i] for i in range(len(MeV_Estimated_Fluxes)) if Blazar_Classes[i].upper() == 'BLL']))

FSRQ_Flux_Estimates_Err = list(zip(*[MeV_Estimated_Fluxes_Errs[i] for i in range(len(MeV_Estimated_Fluxes_Errs)) if Blazar_Classes[i].upper() == 'FSRQ']))
BLL_Flux_Estimates_Err = list(zip(*[MeV_Estimated_Fluxes_Errs[i] for i in range(len(MeV_Estimated_Fluxes_Errs)) if Blazar_Classes[i].upper() == 'BLL']))

FSRQ_Flux_Estimates_Upper_Bound = [[a + b for a, b in zip(x, y)] for x, y in zip(FSRQ_Flux_Estimates, FSRQ_Flux_Estimates_Err)]
FSRQ_Flux_Estimates_Lower_Bound = [[a - b for a, b in zip(x, y)] for x, y in zip(FSRQ_Flux_Estimates, FSRQ_Flux_Estimates_Err)]

BLL_Flux_Estimates_Upper_Bound = [[a + b for a, b in zip(x, y)] for x, y in zip(BLL_Flux_Estimates, BLL_Flux_Estimates_Err)]
BLL_Flux_Estimates_Lower_Bound = [[a - b for a, b in zip(x, y)] for x, y in zip(BLL_Flux_Estimates, BLL_Flux_Estimates_Err)]

# Import Sensitivity Information for GRAMS Balloon, GRAMS Satellite, AMEGO-X, newASTROGAM, and COSI.

# GRAMS Balloon and Satellite: https://arxiv.org/pdf/1901.03430 (Figure 7.)
# AMEGO-X: https://arxiv.org/pdf/2208.04990 (Figure 3.)
# newASTROGAM: https://arxiv.org/pdf/2507.08133 (Figure 1.)
# COSI: https://arxiv.org/pdf/2308.12362 (Right Panel, Figure 2.)

Sensitivity_Data = Table.read(catalog_dir + 'Sensitivity_Data_Table.fits')

Select_Energy_Values = Sensitivity_Data['Energy'].tolist()
GRAMS_Balloon_Sensitivity = Sensitivity_Data['GRAMS_Balloon_Sensitivity'].tolist()
GRAMS_Satellite_Sensitivity = Sensitivity_Data['GRAMS_Satellite_Sensitivity'].tolist()
AMEGO_X_Sensitivity = Sensitivity_Data['AMEGO_X_Sensitivity'].tolist()
newASTROGAM_Sensitivity = Sensitivity_Data['newASTROGAM_Sensitivity'].tolist()
COSI_Sensitivity = Sensitivity_Data['COSI_Sensitivity'].tolist()

# Plot N(>S) for selected energies.

set_rc_params(fontsize=18)

selected_indices = [1, 2, 4, 5, 7, 8]

sens = np.array(Sensitivity_List)
edges = np.zeros(len(sens) + 1)
edges[1:-1] = np.sqrt(sens[:-1] * sens[1:])
edges[0] = sens[0]**2 / edges[1]
edges[-1] = sens[-1]**2 / edges[-2]

fig, axes = plt.subplots(3, 2, sharex=True, sharey=True, figsize=(12, 15))
axes = axes.flatten()

for ax, i in zip(axes, selected_indices):
    N_S_Counts_All = [len([x for x in MeV_Flux_Estimates_By_Band[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]
    N_S_Counts_FSRQ = [len([x for x in FSRQ_Flux_Estimates[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]
    N_S_Counts_BLL = [len([x for x in BLL_Flux_Estimates[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]
    
    N_S_Counts_FSRQ_Upper = [len([x for x in FSRQ_Flux_Estimates_Upper_Bound[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]
    N_S_Counts_FSRQ_Lower = [len([x for x in FSRQ_Flux_Estimates_Lower_Bound[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]
    
    N_S_Counts_BLL_Upper = [len([x for x in BLL_Flux_Estimates_Upper_Bound[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]
    N_S_Counts_BLL_Lower = [len([x for x in BLL_Flux_Estimates_Lower_Bound[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]

    
    #ax.stairs(N_S_Counts_All, edges, color='black', label='All', baseline=None)
    ax.stairs(N_S_Counts_FSRQ, edges, color='blue', label='Matched FSRQ', baseline=None)
    ax.stairs(N_S_Counts_BLL, edges, color='red', label='Matched BLL', baseline=None)
    #ax.stairs(N_S_Counts_FSRQ_Upper, edges, baseline=N_S_Counts_FSRQ_Lower, fill=True, color='blue', alpha=0.3)
    #ax.stairs(N_S_Counts_BLL_Upper, edges, baseline=N_S_Counts_BLL_Lower, fill=True, color='red', alpha=0.3)
    
    #ax.plot(Sensitivity_List, N_S_Marcotulli[i], label='Marcotulli al. (2022) BAT FSRQ LDDE', linestyle='--', color='blue')
    ax.plot(Sensitivity_List, N_S_Rajguru[i], label='Rajguru et al. (2025) LAT FSRQ LDDE', linestyle='-.', color='blue')
    ax.plot(Sensitivity_List, N_S_Ajello[i], label='Ajello et al. (2013) LAT BLL LDDE', linestyle='--', color='red')
    ax.plot(Sensitivity_List, N_S_Toda[i], label='Toda et al. (2020) BAT FSRQ LDDE', linestyle='--',color='blue')
    
    ax.axvline(GRAMS_Balloon_Sensitivity[i], linestyle='--', color='grey')
    ax.axvline(GRAMS_Satellite_Sensitivity[i], linestyle='-.', color='grey')
    ax.axvline(newASTROGAM_Sensitivity[i], linestyle='--', color='magenta')
    ax.axvline(AMEGO_X_Sensitivity[i], linestyle='--', color='orange')
        
    if i <= 4:
        ax.axvline(COSI_Sensitivity[i], linestyle='--', color='Green')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    #ax.axhline(y=1, color='black', linestyle='--', label='1 Source Detection')
    ax.tick_params()
    ax.set_title(f"{Select_Energy_Values[i]} MeV")
    
for ax in axes:
    ax.label_outer()

fig.supxlabel(r'Sensitivity, $S$ [erg/cm$^{2}$/s]', y=0.019, x=0.53)
fig.supylabel(r'Number of Detectable Sources, N($>$S) [4$\pi$ str]')

handles, labels = axes[0].get_legend_handles_labels()

extra_lines = [
    plt.Line2D([0], [0], color='grey', linestyle='--', label=r'GRAMS Balloon ($T_{eff}$ = 35 days)'),
    plt.Line2D([0], [0], color='grey', linestyle='-.', label=r'GRAMS Satellite ($T_{eff}$ = 1 year)'),
    plt.Line2D([0], [0], color='orange', linestyle='--', label=r'AMEGO-X ($T_{eff}$ = 3 years)'),
    plt.Line2D([0], [0], color='magenta', linestyle='--', label=r'newASTROGAM ($T_{eff}$ = 3 years)'),
    plt.Line2D([0], [0], color='green', linestyle='--', label=r'COSI ($T_{eff}$ = 2 years)'),
]

handles += extra_lines
labels += [l.get_label() for l in extra_lines]

fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.53, -0.075), ncol=3, frameon=False, reverse=False, columnspacing=1.2, handletextpad=0.5, fontsize=15)

plt.ylim(0.5,2000)
plt.xlim(1e-13, 1e-9)
plt.tight_layout()

plt.savefig(outdir + '/N_S_MeV_Blazars_Forecast.png', bbox_inches='tight', dpi=400)
plt.savefig(outdir + '/N_S_MeV_Blazars_Forecast.pdf', bbox_inches='tight', dpi=400)

plt.show()
plt.close()

selected_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8]

sens = np.array(Sensitivity_List)
edges = np.zeros(len(sens) + 1)
edges[1:-1] = np.sqrt(sens[:-1] * sens[1:])
edges[0] = sens[0]**2 / edges[1]
edges[-1] = sens[-1]**2 / edges[-2]

for i in selected_indices:
    fig, ax = plt.subplots(figsize=(11, 6))

    N_S_Counts_All = [len([x for x in MeV_Flux_Estimates_By_Band[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]
    N_S_Counts_FSRQ = [len([x for x in FSRQ_Flux_Estimates[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]
    N_S_Counts_BLL = [len([x for x in BLL_Flux_Estimates[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]

    ax.stairs(N_S_Counts_All, edges, color='black', label='All', baseline=None)
    ax.stairs(N_S_Counts_FSRQ, edges, color='blue', label='FSRQ', baseline=None)
    ax.stairs(N_S_Counts_BLL, edges, color='red', label='BLL', baseline=None)

    ax.plot(Sensitivity_List, N_S_Marcotulli[i], label='Marcotulli et al. (2022) BAT FSRQ LDDE', linestyle='--', color='blue')
    ax.plot(Sensitivity_List, N_S_Rajguru[i], label='Rajguru et al. (2025) LAT FSRQ LDDE', linestyle='-.', color='blue')
    ax.plot(Sensitivity_List, N_S_Ajello[i], label='Ajello et al. (2013) LAT BLL LDDE', linestyle='--', color='red')

    ax.axvline(GRAMS_Balloon_Sensitivity[i], linestyle='--', color='grey')
    ax.axvline(GRAMS_Satellite_Sensitivity[i], linestyle='-.', color='grey')
    ax.axvline(newASTROGAM_Sensitivity[i], linestyle='--', color='magenta')
    ax.axvline(AMEGO_X_Sensitivity[i], linestyle='--', color='orange')

    if i <= 4:
        ax.axvline(COSI_Sensitivity[i], linestyle='--', color='Green')

    ax.set_xscale('log')
    ax.set_yscale('log')

    ax.axhline(y=1, color='black', linestyle='--', label='1 Source Detection')
    ax.tick_params(labelsize=14)
    ax.set_title(f"{Select_Energy_Values[i]} MeV", fontsize=17)

    ax.set_xlabel(r'$S$ [erg/cm$^{2}$/s]', fontsize=17)
    ax.set_ylabel(r'N(>S) [4$\pi$ str]', fontsize=15)
    ax.set_ylim(0.5, 10000)

    handles, labels = ax.get_legend_handles_labels()

    extra_lines = [
        plt.Line2D([0], [0], color='grey', linestyle='--', label='GRAMS Balloon'),
        plt.Line2D([0], [0], color='grey', linestyle='-.', label='GRAMS Satellite'),
        plt.Line2D([0], [0], color='orange', linestyle='--', label='AMEGO-X'),
        plt.Line2D([0], [0], color='magenta', linestyle='--', label='newASTROGAM'),
        plt.Line2D([0], [0], color='green', linestyle='--', label='COSI'),
    ]

    handles += extra_lines
    labels += [l.get_label() for l in extra_lines]

    ax.legend(handles, labels, loc='center left', bbox_to_anchor=(1.02, 0.5), ncol=1, fontsize=15, frameon=False, handletextpad=0.5)

    plt.tight_layout()

    energy_label = str(Select_Energy_Values[i]).replace('.', '_')  # safe for filenames
    plt.savefig(f'{outdir}/N_S_MeV_Blazars_Forecast_{energy_label}_MeV.png', bbox_inches='tight', dpi=400)
    #plt.savefig(f'{outdir}/N_S_MeV_Blazars_Forecast_{energy_label}MeV.pdf', bbox_inches='tight', dpi=400)

    plt.show()
    plt.close(fig)
    
selected_indices = [2]

sens = np.array(Sensitivity_List)
edges = np.zeros(len(sens) + 1)
edges[1:-1] = np.sqrt(sens[:-1] * sens[1:])
edges[0] = sens[0]**2 / edges[1]
edges[-1] = sens[-1]**2 / edges[-2]

for i in selected_indices:
    fig, ax = plt.subplots(figsize=(11, 6))

    N_S_Counts_All = [len([x for x in MeV_Flux_Estimates_By_Band[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]
    N_S_Counts_FSRQ = [len([x for x in FSRQ_Flux_Estimates[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]
    N_S_Counts_BLL = [len([x for x in BLL_Flux_Estimates[i] if x >= Sensitivity_List[s]]) for s in range(len(Sensitivity_List))]

    ax.stairs(N_S_Counts_All, edges, color='black', label='All', baseline=None)
    ax.stairs(N_S_Counts_FSRQ, edges, color='blue', label='FSRQ', baseline=None)
    ax.stairs(N_S_Counts_BLL, edges, color='red', label='BLL', baseline=None)

    ax.plot(Sensitivity_List, N_S_Marcotulli[i], label='Marcotulli al. (2022) BAT FSRQ LDDE', linestyle='--', color='blue')
    ax.plot(Sensitivity_List, N_S_Rajguru[i], label='Rajguru et al. (2025) LAT FSRQ LDDE', linestyle='-.', color='blue')
    ax.plot(Sensitivity_List, N_S_Ajello[i], label='Ajello et al. (2013) LAT BLL LDDE', linestyle='--', color='red')

    ax.axvline(4.4e-11, linestyle='--', color='grey')

    ax.set_xscale('log')
    ax.set_yscale('log')

    ax.axhline(y=1, color='black', linestyle='--', label='1 Source Detection')
    ax.tick_params(labelsize=14)
    ax.set_title(f"{Select_Energy_Values[i]} MeV", fontsize=17)

    ax.set_xlabel(r'Sensitivity, $S$ [erg/cm$^{2}$/s]', fontsize=17)
    ax.set_ylabel(r'N(>S) [4$\pi$ str]', fontsize=15)
    ax.set_ylim(0.5, 10000)

    handles, labels = ax.get_legend_handles_labels()

    extra_lines = [
        plt.Line2D([0], [0], color='grey', linestyle='--', label='GRAMS ULDB' + r'(S(1 MeV) = 4.4e-11 $\mathrm{erg/cm^2/s}$)'),
    ]

    handles += extra_lines
    labels += [l.get_label() for l in extra_lines]

    ax.legend(handles, labels, loc='center left', bbox_to_anchor=(1.02, 0.5), ncol=1, fontsize=13, frameon=False, handletextpad=0.5)

    plt.tight_layout()

    energy_label = str(Select_Energy_Values[i]).replace('.', '_')
    plt.savefig(f'{outdir}/GRAMS_APRA_N_S_{energy_label}_MeV.pdf', bbox_inches='tight', dpi=400)

    plt.show()
    plt.close(fig)
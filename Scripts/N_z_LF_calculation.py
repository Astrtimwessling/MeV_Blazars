import yaml
import matplotlib.pyplot as plt
import time
import argparse
import numpy as np

from astropy.table import Table, hstack
from scipy.integrate import quad
from functools import partial

from src.LDDE_Luminosity_Functions import LDDE1, LDDE2, LDDE3, LDDE_BLL1, dN_dz, LDDE_BLL2, convert_edges, LF_BAND, bol_to_band_offset
from src.SED_Models import nuLnu_LP, nuLnu_SBPL

start = time.time()

config_dir = '/home/alab_student/Tim/Projects/MeV_Blazars/Scripts/Configs/'

parser = argparse.ArgumentParser(description="Run script with YAML config")
parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
args = parser.parse_args()

with open(args.config, 'r') as f:
    config = yaml.safe_load(f)
    
out_dir = config['Out_dir']
    
Catalog = Table.read(config['Catalog_dir'] + config['Catalog_Name'])
LP_FSRQ_Mask = (Catalog[config['columns']['SED_Type']] == 'LP') & (Catalog[config['columns']['Class']] == 'FSRQ')
FSRQ_Catalog = Catalog[LP_FSRQ_Mask]

SBPL_BLL_Mask = (Catalog[config['columns']['SED_Type']] == 'SBPL') &  (Catalog[config['columns']['Class']] == 'BLL')
BLL_Catalog = Catalog[SBPL_BLL_Mask]

LP_BLL_Mask = (Catalog[config['columns']['SED_Type']] == 'LP') & (Catalog[config['columns']['Class']] == 'BLL')
BLL_LP_Catalog = Catalog[LP_BLL_Mask]

Sensitivity_Data = Table.read(config['Catalog_dir'] + 'Sensitivity_Data_Table.fits')

GRAMS_Balloon_Energy = Sensitivity_Data['Energy'].tolist()

GRAMS_Balloon_Sensitivity = Sensitivity_Data['GRAMS_Balloon_Sensitivity'].tolist()
GRAMS_Satellite_Sensitivity = Sensitivity_Data['GRAMS_Satellite_Sensitivity'].tolist()
newASTROGAM_sensitivity = Sensitivity_Data['newASTROGAM_Sensitivity'].tolist()
AMEGO_X_sensitivity = Sensitivity_Data['AMEGO_X_Sensitivity'].tolist()

z_space = list(np.linspace(0, 8, 100)) + [1, 2, 3, 4, 5, 6, 7]
z_space_bll = list(np.linspace(0, 6, 100)) + [1, 1.5, 2.0, 2.5, 3, 4, 5]
z_space_bll.sort()
z_space.sort()

GRAMS_Flux_Bins = [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]

LF_BAND = {LDDE1: (0.014, 0.195), 
           LDDE3: (0.014, 0.195), 
           LDDE2: (1e2, 1e6), 
           LDDE_BLL1: (1e2, 1e5), 
           LDDE_BLL2: (1e2, 1e5)}

FSRQ_cmap = plt.get_cmap('Blues')
FSRQ_colors = [FSRQ_cmap(x) for x in np.linspace(0.4, 0.9, 5)]

print("Calculating counts for FSRQs...")

N_z_GRAMS_Balloon_LDDE_FSRQ1 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]   
N_z_GRAMS_Satellite_LDDE_FSRQ1 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]
N_z_newASTROGAM_LDDE_FSRQ1 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]
N_z_AMEGO_X_LDDE_FSRQ1 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))] 

N_z_GRAMS_Balloon_LDDE_FSRQ2 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]   
N_z_GRAMS_Satellite_LDDE_FSRQ2 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]
N_z_newASTROGAM_LDDE_FSRQ2 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]
N_z_AMEGO_X_LDDE_FSRQ2 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))] 

N_z_GRAMS_Balloon_LDDE_FSRQ3 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]   
N_z_GRAMS_Satellite_LDDE_FSRQ3 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]
N_z_newASTROGAM_LDDE_FSRQ3 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]
N_z_AMEGO_X_LDDE_FSRQ3 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))] 

FSRQ_Catalog.sort(config['columns']['L0'])

fsrq_bins = [list(b) for b in FSRQ_Catalog[config['columns']['lum_bin']]]
fsrq_templates = [partial(nuLnu_LP, L0=r[config['columns']['L0']],
                          alpha=r[config['columns']['LP_Alpha']],
                          beta=r[config['columns']['LP_Beta']], E0=1.0)
                  for r in FSRQ_Catalog]
fsrq_log_edges = [b[0] for b in fsrq_bins] + [fsrq_bins[-1][1]]

fsrq_edges = {LF: convert_edges(fsrq_log_edges, fsrq_templates, LF_BAND[LF])
              for LF in (LDDE1, LDDE2, LDDE3)}
for LF, e in fsrq_edges.items():
    print(LF.__name__, np.round(e, 2))

LF_Z_MAX = {LDDE1: 6.0, LDDE2: 5.0, LDDE3: 6.0}
LF_Z_MIN = {LDDE1: 0.0, LDDE2: 0.0001, LDDE3: 0.0}

def N_above_z(dNdz_func, z_low, LF, S, E):
    """All-sky N(>z_low) for one bin; zero if z_low is beyond the LF's range."""
    lo = max(z_low, LF_Z_MIN[LF])
    hi = LF_Z_MAX[LF]
    if lo >= hi:
        return 0.0
    return quad(dNdz_func, lo, hi, args=(S, E), epsabs=1e-6, epsrel=1e-4)[0] * 4 * np.pi

n_bins = len(FSRQ_Catalog)
for i in range(n_bins):
    print(i)
    tmpl = fsrq_templates[i]

    dN_dz1 = partial(dN_dz, LDDE=LDDE1, i=i, Lum_bin=fsrq_bins[i], nuLnu=tmpl, n_bins=n_bins,
                     Lum_bin_band=(fsrq_edges[LDDE1][i], fsrq_edges[LDDE1][i+1]))
    dN_dz2 = partial(dN_dz, LDDE=LDDE2, i=i, Lum_bin=fsrq_bins[i], nuLnu=tmpl, n_bins=n_bins,
                     Lum_bin_band=(fsrq_edges[LDDE2][i], fsrq_edges[LDDE2][i+1]))
    dN_dz3 = partial(dN_dz, LDDE=LDDE3, i=i, Lum_bin=fsrq_bins[i], nuLnu=tmpl, n_bins=n_bins,
                     Lum_bin_band=(fsrq_edges[LDDE3][i], fsrq_edges[LDDE3][i+1]))

    for f, E in enumerate(GRAMS_Flux_Bins):
        for zi, z_low in enumerate(z_space):

            N_z_GRAMS_Balloon1   = N_above_z(dN_dz1, z_low, LDDE1, GRAMS_Balloon_Sensitivity[f], E)
            N_z_GRAMS_Satellite1 = N_above_z(dN_dz1, z_low, LDDE1, GRAMS_Satellite_Sensitivity[f], E)
            N_z_newASTROGAM1     = N_above_z(dN_dz1, z_low, LDDE1, newASTROGAM_sensitivity[f], E)
            N_z_AMEGO_X1         = N_above_z(dN_dz1, z_low, LDDE1, AMEGO_X_sensitivity[f], E)

            N_z_GRAMS_Balloon2   = N_above_z(dN_dz2, z_low, LDDE2, GRAMS_Balloon_Sensitivity[f], E)
            N_z_GRAMS_Satellite2 = N_above_z(dN_dz2, z_low, LDDE2, GRAMS_Satellite_Sensitivity[f], E)
            N_z_newASTROGAM2     = N_above_z(dN_dz2, z_low, LDDE2, newASTROGAM_sensitivity[f], E)
            N_z_AMEGO_X2         = N_above_z(dN_dz2, z_low, LDDE2, AMEGO_X_sensitivity[f], E)

            N_z_GRAMS_Balloon3   = N_above_z(dN_dz3, z_low, LDDE3, GRAMS_Balloon_Sensitivity[f], E)
            N_z_GRAMS_Satellite3 = N_above_z(dN_dz3, z_low, LDDE3, GRAMS_Satellite_Sensitivity[f], E)
            N_z_newASTROGAM3     = N_above_z(dN_dz3, z_low, LDDE3, newASTROGAM_sensitivity[f], E)
            N_z_AMEGO_X3         = N_above_z(dN_dz3, z_low, LDDE3, AMEGO_X_sensitivity[f], E)

            N_z_GRAMS_Balloon_LDDE_FSRQ1[zi][f]   += N_z_GRAMS_Balloon1
            N_z_GRAMS_Satellite_LDDE_FSRQ1[zi][f] += N_z_GRAMS_Satellite1
            N_z_newASTROGAM_LDDE_FSRQ1[zi][f]     += N_z_newASTROGAM1
            N_z_AMEGO_X_LDDE_FSRQ1[zi][f]         += N_z_AMEGO_X1

            N_z_GRAMS_Balloon_LDDE_FSRQ2[zi][f]   += N_z_GRAMS_Balloon2
            N_z_GRAMS_Satellite_LDDE_FSRQ2[zi][f] += N_z_GRAMS_Satellite2
            N_z_newASTROGAM_LDDE_FSRQ2[zi][f]     += N_z_newASTROGAM2
            N_z_AMEGO_X_LDDE_FSRQ2[zi][f]         += N_z_AMEGO_X2

            N_z_GRAMS_Balloon_LDDE_FSRQ3[zi][f]   += N_z_GRAMS_Balloon3
            N_z_GRAMS_Satellite_LDDE_FSRQ3[zi][f] += N_z_GRAMS_Satellite3
            N_z_newASTROGAM_LDDE_FSRQ3[zi][f]     += N_z_newASTROGAM3
            N_z_AMEGO_X_LDDE_FSRQ3[zi][f]         += N_z_AMEGO_X3

BLL_cmap = plt.get_cmap('Reds')
BLL_colors = [BLL_cmap(x) for x in np.linspace(0.4, 0.9, 3)]

"""
print("Calculating counts for SBPL type BLLs...")         

N_z_GRAMS_Balloon_LDDE_BLL1 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]   
N_z_GRAMS_Satellite_LDDE_BLL1 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]
N_z_newASTROGAM_LDDE_BLL1 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]
N_z_AMEGO_X_LDDE_BLL1 = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))] 

for i in range(len(BLL_Catalog)):
    Lum_bin = BLL_Catalog[config['columns']['lum_bin']].tolist()[i]
    L0 =  BLL_Catalog[config['columns']['L0']].tolist()[i]
    Eb =  BLL_Catalog[config['columns']['Break_Energy']].tolist()[i]
    Index1 =  BLL_Catalog[config['columns']['Index1']].tolist()[i]
    Index2 =  BLL_Catalog[config['columns']['Index2']].tolist()[i]
    Beta = BLL_Catalog[config['columns']['Curvature']].tolist()[i]
    
    nuLnu_SBPL_bin = partial(nuLnu_SBPL, L0=L0, Eb=Eb, alpha1=Index1, alpha2=Index2, s=Beta)
        
    for f in range(len(GRAMS_Flux_Bins)):
        for zi in range(len(z_space_bll)):
            log_L_max = Lum_bin[1]

            dN_dz_BLL_SBPL = partial(dN_dz, LDDE=LDDE_BLL2, log_L_max=log_L_max, i=i, Lum_bin=Lum_bin, nuLnu=nuLnu_SBPL_bin)
            
            N_z_GRAMS_Balloon = quad(dN_dz_BLL_SBPL, z_space_bll[zi], 6, args=(GRAMS_Balloon_Sensitivity[f], GRAMS_Flux_Bins[f]))[0] * 4 * np.pi
            N_z_GRAMS_Satellite = quad(dN_dz_BLL_SBPL, z_space_bll[zi], 6, args=(GRAMS_Satellite_Sensitivity[f], GRAMS_Flux_Bins[f]))[0] * 4 * np.pi
            N_z_newASTROGAM = quad(dN_dz_BLL_SBPL, z_space_bll[zi], 6, args=(newASTROGAM_sensitivity[f], GRAMS_Flux_Bins[f]))[0] * 4 * np.pi
            N_z_AMEGO_X = quad(dN_dz_BLL_SBPL, z_space_bll[zi], 6, args=(AMEGO_X_sensitivity[f], GRAMS_Flux_Bins[f]))[0] * 4 * np.pi
        
            N_z_GRAMS_Balloon_LDDE_BLL1[zi][f] += N_z_GRAMS_Balloon
            N_z_GRAMS_Satellite_LDDE_BLL1[zi][f] += N_z_GRAMS_Satellite
            N_z_newASTROGAM_LDDE_BLL1[zi][f] += N_z_newASTROGAM
            N_z_AMEGO_X_LDDE_BLL1[zi][f] += N_z_AMEGO_X
            
"""
print("Calculating counts for LP type BLLs...")           

N_z_GRAMS_Balloon_LDDE_BLL1_LP = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]   
N_z_GRAMS_Satellite_LDDE_BLL1_LP = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]
N_z_newASTROGAM_LDDE_BLL1_LP = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]
N_z_AMEGO_X_LDDE_BLL1_LP = [[0 for _ in range(len(GRAMS_Flux_Bins))] for _ in range(len(z_space))]    

BLL_LP_Catalog.sort(config['columns']['L0'])

BLL_LP_bins = [list(b) for b in BLL_LP_Catalog[config['columns']['lum_bin']]]
BLL_LP_templates = [partial(nuLnu_LP, L0=r[config['columns']['L0']],
                          alpha=r[config['columns']['LP_Alpha']],
                          beta=r[config['columns']['LP_Beta']], E0=1)
                  for r in BLL_LP_Catalog]

BLL_LP_log_edges = [b[0] for b in BLL_LP_bins] + [BLL_LP_bins[-1][1]]
BLL_LP_edges = {LDDE_BLL1: convert_edges(BLL_LP_log_edges, BLL_LP_templates, LF_BAND[LDDE_BLL1]),
                LDDE_BLL2: convert_edges(BLL_LP_log_edges, BLL_LP_templates, LF_BAND[LDDE_BLL2])}

for LDDE, e in BLL_LP_edges.items():
    print(LDDE.__name__, np.round(e, 2))
    
LF_Z_MAX = {LDDE_BLL1: 6.0, LDDE_BLL2: 6.0}
LF_Z_MIN = {LDDE_BLL1: 0.0, LDDE_BLL2: 0.0001}

n_bins = len(BLL_LP_Catalog)

for i in range(n_bins):
    print(i)
    tmpl = BLL_LP_templates[i]
    
    dN_dz_BLL_LP = partial(dN_dz, LDDE=LDDE_BLL2, i=i, Lum_bin=BLL_LP_bins[i], nuLnu=tmpl, n_bins=n_bins, Lum_bin_band=(BLL_LP_edges[LDDE_BLL2][i], BLL_LP_edges[LDDE_BLL2][i+1]))
    
    for f, E in enumerate(GRAMS_Balloon_Energy):
        for zi, z_low in enumerate(z_space_bll):
            N_z_GRAMS_Balloon = N_above_z(dN_dz_BLL_LP, z_low, LDDE_BLL2, GRAMS_Balloon_Sensitivity[f], E)
            N_z_GRAMS_Satellite = N_above_z(dN_dz_BLL_LP, z_low, LDDE_BLL2, GRAMS_Satellite_Sensitivity[f], E)
            N_z_newASTROGAM = N_above_z(dN_dz_BLL_LP, z_low, LDDE_BLL2, newASTROGAM_sensitivity[f], E)
            N_z_AMEGO_X = N_above_z(dN_dz_BLL_LP, z_low, LDDE_BLL2, AMEGO_X_sensitivity[f], E)

            N_z_GRAMS_Balloon_LDDE_BLL1_LP[zi][f] += N_z_GRAMS_Balloon
            N_z_GRAMS_Satellite_LDDE_BLL1_LP[zi][f] += N_z_GRAMS_Satellite
            N_z_newASTROGAM_LDDE_BLL1_LP[zi][f] += N_z_newASTROGAM
            N_z_AMEGO_X_LDDE_BLL1_LP[zi][f] += N_z_AMEGO_X
        
#N_z_GRAMS_Balloon_BLL_LDDE_SBPL = list(zip(*N_z_GRAMS_Balloon_LDDE_BLL1))
#N_z_GRAMS_Satellite_BLL_LDDE_SBPL = list(zip(*N_z_GRAMS_Satellite_LDDE_BLL1))
#N_z_newASTROGAM_BLL_LDDE_SBPL = list(zip(*N_z_newASTROGAM_LDDE_BLL1))
#N_z_AMEGO_X_BLL_LDDE_SBPL = list(zip(*N_z_AMEGO_X_LDDE_BLL1))

N_z_GRAMS_Balloon_BLL_LDDE_LP = list(zip(*N_z_GRAMS_Balloon_LDDE_BLL1_LP))
N_z_GRAMS_Satellite_BLL_LDDE_LP = list(zip(*N_z_GRAMS_Satellite_LDDE_BLL1_LP))
N_z_newASTROGAM_BLL_LDDE_LP = list(zip(*N_z_newASTROGAM_LDDE_BLL1_LP))
N_z_AMEGO_X_BLL_LDDE_LP = list(zip(*N_z_AMEGO_X_LDDE_BLL1_LP)) 

N_z_GRAMS_Balloon_FSRQ_LDDE1 = list(zip(*N_z_GRAMS_Balloon_LDDE_FSRQ1))
N_z_GRAMS_Satellite_FSRQ_LDDE1 = list(zip(*N_z_GRAMS_Satellite_LDDE_FSRQ1))
N_z_newASTROGAM_FSRQ_LDDE1 = list(zip(*N_z_newASTROGAM_LDDE_FSRQ1))
N_z_AMEGO_X_FSRQ_LDDE1 = list(zip(*N_z_AMEGO_X_LDDE_FSRQ1))

N_z_GRAMS_Balloon_FSRQ_LDDE2 = list(zip(*N_z_GRAMS_Balloon_LDDE_FSRQ2))
N_z_GRAMS_Satellite_FSRQ_LDDE2 = list(zip(*N_z_GRAMS_Satellite_LDDE_FSRQ2))
N_z_newASTROGAM_FSRQ_LDDE2 = list(zip(*N_z_newASTROGAM_LDDE_FSRQ2))
N_z_AMEGO_X_FSRQ_LDDE2 = list(zip(*N_z_AMEGO_X_LDDE_FSRQ2))

N_z_GRAMS_Balloon_FSRQ_LDDE3 = list(zip(*N_z_GRAMS_Balloon_LDDE_FSRQ3))
N_z_GRAMS_Satellite_FSRQ_LDDE3 = list(zip(*N_z_GRAMS_Satellite_LDDE_FSRQ3))
N_z_newASTROGAM_FSRQ_LDDE3 = list(zip(*N_z_newASTROGAM_LDDE_FSRQ3))
N_z_AMEGO_X_FSRQ_LDDE3 = list(zip(*N_z_AMEGO_X_LDDE_FSRQ3))

N_z_GRAMS_Balloon_BLL_LDDE_all = []
N_z_GRAMS_Satellite_BLL_LDDE_all = []
N_z_newASTROGAM_BLL_LDDE_all = []
N_z_AMEGO_X_BLL_LDDE_all = []

for s in range(len(N_z_GRAMS_Balloon_BLL_LDDE_LP)):
    #N_z_GRAMS_Balloon_BLL_LDDE_all.append([N_z_GRAMS_Balloon_BLL_LDDE_SBPL[s][f] + N_z_GRAMS_Balloon_BLL_LDDE_LP[s][f] for f in range(len(N_z_GRAMS_Balloon_BLL_LDDE_SBPL[s]))])
    #N_z_GRAMS_Satellite_BLL_LDDE_all.append([N_z_GRAMS_Satellite_BLL_LDDE_SBPL[s][f] + N_z_GRAMS_Satellite_BLL_LDDE_LP[s][f] for f in range(len(N_z_GRAMS_Satellite_BLL_LDDE_SBPL[s]))])
    #N_z_newASTROGAM_BLL_LDDE_all.append([N_z_newASTROGAM_BLL_LDDE_SBPL[s][f] + N_z_newASTROGAM_BLL_LDDE_LP[s][f] for f in range(len(N_z_newASTROGAM_BLL_LDDE_SBPL[s]))])
    #N_z_AMEGO_X_BLL_LDDE_all.append([N_z_AMEGO_X_BLL_LDDE_SBPL[s][f] + N_z_AMEGO_X_BLL_LDDE_LP[s][f] for f in   range(len(N_z_AMEGO_X_BLL_LDDE_SBPL[s]))])
    
    N_z_GRAMS_Balloon_BLL_LDDE_all.append([N_z_GRAMS_Balloon_BLL_LDDE_LP[s][f] for f in range(len(N_z_GRAMS_Balloon_BLL_LDDE_LP[s]))])
    N_z_GRAMS_Satellite_BLL_LDDE_all.append([N_z_GRAMS_Satellite_BLL_LDDE_LP[s][f] for f in range(len(N_z_GRAMS_Satellite_BLL_LDDE_LP[s]))])
    N_z_newASTROGAM_BLL_LDDE_all.append([N_z_newASTROGAM_BLL_LDDE_LP[s][f] for f in range(len(N_z_newASTROGAM_BLL_LDDE_LP[s]))])
    N_z_AMEGO_X_BLL_LDDE_all.append([N_z_AMEGO_X_BLL_LDDE_LP[s][f] for f in   range(len(N_z_AMEGO_X_BLL_LDDE_LP[s]))])

GRAMS_Balloon_Names_LDDE_BLL1 = [f'N_z_GRAMS_Balloon_{GRAMS_Flux_Bins[s]}_LDDE_BLL_MeV' for s in range(len(GRAMS_Flux_Bins))]
GRAMS_Satellite_Names_LDDE_BLL1 = [f'N_z_GRAMS_Satellite_{GRAMS_Flux_Bins[s]}_LDDE_BLL_MeV' for s in range(len(GRAMS_Flux_Bins))]
newASTROGAM_Names_LDDE_BLL1 = [f'N_z_newASTROGAM_{GRAMS_Flux_Bins[s]}_LDDE_BLL_MeV' for s in range(len(GRAMS_Flux_Bins))]
AMEGO_X_Names_LDDE_BLL1 = [f'N_z_AMEGO_X_{GRAMS_Flux_Bins[s]}_LDDE_BLL_MeV' for s in range(len(GRAMS_Flux_Bins))]

GRAMS_Balloon_Names_LDDE_FSRQ1 = [f'N_z_GRAMS_Balloon_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ_MeV' for s in range(len(GRAMS_Flux_Bins))]
GRAMS_Satellite_Names_LDDE_FSRQ1 = [f'N_z_GRAMS_Satellite_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ_MeV' for s in range(len(GRAMS_Flux_Bins))]
newASTROGAM_Names_LDDE_FSRQ1 = [f'N_z_newASTROGAM_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ_MeV' for s in range(len(GRAMS_Flux_Bins))]
AMEGO_X_Names_LDDE_FSRQ1 = [f'N_z_AMEGO_X_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ_MeV' for s in range(len(GRAMS_Flux_Bins))]

GRAMS_Balloon_Names_LDDE_FSRQ2 = [f'N_z_GRAMS_Balloon_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ2_MeV' for s in range(len(GRAMS_Flux_Bins))]
GRAMS_Satellite_Names_LDDE_FSRQ2 = [f'N_z_GRAMS_Satellite_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ2_MeV' for s in range(len(GRAMS_Flux_Bins))]
newASTROGAM_Names_LDDE_FSRQ2 = [f'N_z_newASTROGAM_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ2_MeV' for s in range(len(GRAMS_Flux_Bins))]
AMEGO_X_Names_LDDE_FSRQ2 = [f'N_z_AMEGO_X_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ2_MeV' for s in range(len(GRAMS_Flux_Bins))]

GRAMS_Balloon_Names_LDDE_FSRQ3 = [f'N_z_GRAMS_Balloon_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ3_MeV' for s in range(len(GRAMS_Flux_Bins))]
GRAMS_Satellite_Names_LDDE_FSRQ3 = [f'N_z_GRAMS_Satellite_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ3_MeV' for s in range(len(GRAMS_Flux_Bins))]
newASTROGAM_Names_LDDE_FSRQ3 = [f'N_z_newASTROGAM_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ3_MeV' for s in range(len(GRAMS_Flux_Bins))]
AMEGO_X_Names_LDDE_FSRQ3 = [f'N_z_AMEGO_X_{GRAMS_Flux_Bins[s]}_LDDE_FSRQ3_MeV' for s in range(len(GRAMS_Flux_Bins))]

All_Names = GRAMS_Balloon_Names_LDDE_BLL1 + GRAMS_Satellite_Names_LDDE_BLL1 + newASTROGAM_Names_LDDE_BLL1 + AMEGO_X_Names_LDDE_BLL1 + GRAMS_Balloon_Names_LDDE_FSRQ1 + GRAMS_Satellite_Names_LDDE_FSRQ1 + newASTROGAM_Names_LDDE_FSRQ1 + AMEGO_X_Names_LDDE_FSRQ1 + GRAMS_Balloon_Names_LDDE_FSRQ2 + GRAMS_Satellite_Names_LDDE_FSRQ2 + newASTROGAM_Names_LDDE_FSRQ2 + AMEGO_X_Names_LDDE_FSRQ2

GRAMS_Balloon_N_z_Data_Output_Table_BLL = Table(N_z_GRAMS_Balloon_BLL_LDDE_all, names=GRAMS_Balloon_Names_LDDE_BLL1)
GRAMS_Satellite_N_z_Data_Output_Table_BLL = Table(N_z_GRAMS_Satellite_BLL_LDDE_all, names=GRAMS_Satellite_Names_LDDE_BLL1)
newASTROGAM_N_z_Data_Output_Table_BLL = Table(N_z_newASTROGAM_BLL_LDDE_all, names=newASTROGAM_Names_LDDE_BLL1)
AMEGO_X_N_z_Data_Output_Table_BLL = Table(N_z_AMEGO_X_BLL_LDDE_all, names=AMEGO_X_Names_LDDE_BLL1)

GRAMS_Balloon_N_z_Data_Output_Table_FSRQ1 = Table(N_z_GRAMS_Balloon_FSRQ_LDDE1, names=GRAMS_Balloon_Names_LDDE_FSRQ1)
GRAMS_Satellite_N_z_Data_Output_Table_FSRQ1 = Table(N_z_GRAMS_Satellite_FSRQ_LDDE1, names=GRAMS_Satellite_Names_LDDE_FSRQ1)
newASTROGAM_N_z_Data_Output_Table_FSRQ1 = Table(N_z_newASTROGAM_FSRQ_LDDE1, names=newASTROGAM_Names_LDDE_FSRQ1)
AMEGO_X_N_z_Data_Output_Table_FSRQ1 = Table(N_z_AMEGO_X_FSRQ_LDDE1, names=AMEGO_X_Names_LDDE_FSRQ1)

GRAMS_Balloon_N_z_Data_Output_Table_FSRQ2 = Table(N_z_GRAMS_Balloon_FSRQ_LDDE2, names=GRAMS_Balloon_Names_LDDE_FSRQ2)
GRAMS_Satellite_N_z_Data_Output_Table_FSRQ2 = Table(N_z_GRAMS_Satellite_FSRQ_LDDE2, names=GRAMS_Satellite_Names_LDDE_FSRQ2)
newASTROGAM_N_z_Data_Output_Table_FSRQ2 = Table(N_z_newASTROGAM_FSRQ_LDDE2, names=newASTROGAM_Names_LDDE_FSRQ2)
AMEGO_X_N_z_Data_Output_Table_FSRQ2 = Table(N_z_AMEGO_X_FSRQ_LDDE2, names=AMEGO_X_Names_LDDE_FSRQ2)

GRAMS_Balloon_N_z_Data_Output_Table_FSRQ3 = Table(N_z_GRAMS_Balloon_FSRQ_LDDE3, names=GRAMS_Balloon_Names_LDDE_FSRQ3)
GRAMS_Satellite_N_z_Data_Output_Table_FSRQ3 = Table(N_z_GRAMS_Satellite_FSRQ_LDDE3, names=GRAMS_Satellite_Names_LDDE_FSRQ3)
newASTROGAM_N_z_Data_Output_Table_FSRQ3 = Table(N_z_newASTROGAM_FSRQ_LDDE3, names=newASTROGAM_Names_LDDE_FSRQ3)
AMEGO_X_N_z_Data_Output_Table_FSRQ3 = Table(N_z_AMEGO_X_FSRQ_LDDE3, names=AMEGO_X_Names_LDDE_FSRQ3)

Redshift_Table = Table([z_space, z_space_bll], names=['Redshift', 'BLL_Redshift'])

N_z_Data_Output_Table = hstack([Redshift_Table, GRAMS_Balloon_N_z_Data_Output_Table_BLL, GRAMS_Satellite_N_z_Data_Output_Table_BLL, newASTROGAM_N_z_Data_Output_Table_BLL, AMEGO_X_N_z_Data_Output_Table_BLL, GRAMS_Balloon_N_z_Data_Output_Table_FSRQ1, GRAMS_Satellite_N_z_Data_Output_Table_FSRQ1, newASTROGAM_N_z_Data_Output_Table_FSRQ1, AMEGO_X_N_z_Data_Output_Table_FSRQ1, GRAMS_Balloon_N_z_Data_Output_Table_FSRQ2, GRAMS_Satellite_N_z_Data_Output_Table_FSRQ2, newASTROGAM_N_z_Data_Output_Table_FSRQ2, AMEGO_X_N_z_Data_Output_Table_FSRQ2, GRAMS_Balloon_N_z_Data_Output_Table_FSRQ3, GRAMS_Satellite_N_z_Data_Output_Table_FSRQ3, newASTROGAM_N_z_Data_Output_Table_FSRQ3, AMEGO_X_N_z_Data_Output_Table_FSRQ3])
N_z_Data_Output_Table.write(config['Catalog_dir'] + 'N_z_LF_output.fits', overwrite=True)

end = time.time()
print(f"Run time: {end - start:.2f} seconds")
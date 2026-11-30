import numpy as np

from scipy.special import erf
from scipy.integrate import quad
from scipy.interpolate import interp1d

from src.Luminosity_Formulas import K_Corrected_luminosity, dVdz_dOmega, d_L, k_cross_band
from src.SED_Models import nuLnu_SBPL, nuLnu_LP

# LDDE Luminosity Function for Swift-BAT FSRQs from https://arxiv.org/pdf/2005.02648.
# Parameters are taken from Table 1. 
# A in units of Mpc^-3
# L_c in units of erg s^-1

def LDDE1(L,z, A=10**-13.02,L_c=10**51, gam1=5, gam2=0.8, z_c=1.36, p1=3.58, p2=-7.7, alpha=.42):
    term1 = (A / (np.log(10) * L))
    term2 = (((L/L_c)**gam1) + ((L/L_c)**gam2))**(-1)
    term3 = ((((1+z)/(1+(z_c*(L/10**47.5)**alpha)))**p1) + (((1+z)/(1+(z_c*(L/10**47.5)**alpha)))**p2))**-1
                        
    return term1 * term2 * term3

# LDDE Luminosity Function for Fermi-LAT FSRQs from https://arxiv.org/pdf/2510.05515.
# Parameters are taken from Table 4.
# A in units of Mpc^-3 erg^-1 s 
# L_c in units of erg s^-1
                
def LDDE2(L,z, A=18878.4*10**-13, L_c=1.09*10**48, gam1=0.29, gam2=1.63, z_c=2.05, p1=3.5, p2=-9, alpha=0.22, mu=2.42, beta=0.025, sigma=0.182):
    term1 = (A / (np.log(10) * L))
    term2 = (((L/L_c)**gam1) + ((L/L_c)**gam2))**(-1)
    term3 = ((((1+z)/(1+(z_c*(L/10**48)**alpha)))**(-p1)) + (((1+z)/(1+(z_c*(L/10**48)**alpha)))**(-p2)))**-1
    
    mu_eff = mu + beta*(np.log10(L) - 46)
    
    gamma_min = 1
    gamma_max = 4
    
    norm_min = (gamma_min - mu_eff) / (sigma * np.sqrt(2))
    norm_max = (gamma_max - mu_eff) / (sigma * np.sqrt(2))
    
    gamma_integral = sigma * np.sqrt(2*np.pi) * 0.5 * (erf(norm_max) - erf(norm_min))
    
    return term1 * term2 * term3 * gamma_integral

# LDDE Luminosity Function for Swift-BAT FSRQs from https://iopscience.iop.org/article/10.3847/1538-4357/ac937f/pdf.
# Parameters are listed in the final row of Table 3.
# A in units of Mpc^-3
# L_c in units of erg s^-1

def LDDE3(L,z, A=7.7e-5,L_c=1.55e44, gam1=-3.48, gam2=1.55, z_c=3.51, p1=4.54, p2=-9.43, alpha=2356.08e-8):
    term1 = (A / (np.log(10) * L))
    term2 = (((L/L_c)**gam1) + ((L/L_c)**gam2))**(-1)
    term3 = ((((1+z)/(1+(z_c*(L/10**48.6)**alpha)))**(-p1)) +(((1+z)/(1+(z_c*(L/10**48.6)**alpha)))**(-p2)))**-1
    
    return term1 * term2 * term3

# LDDE Luminosity Function for Fermi-LAT BL Lacs from: https://arxiv.org/pdf/1310.0006.
# Parameters are listed in the row labeled LDDE_1 in Table 3.
# A in units of Mpc^-3 erg^-1 s 
# L_c in units of erg s^-1

def LDDE_BLL1(L,z, A=9.2*1e2*10**-13, L_c=2.43*10**48, gam1=1.12, gam2=3.71, z_c=1.67, p1=4.5, p2=-12.88, alpha=4.46e-2, mu=2.12, beta=6.04e-2, sigma=0.26,tau=0):
    
    gamma_min = 1.45
    gamma_max = 2.8
    
    term1 = (A / (np.log(10) * L))
    term2 = (((L/L_c)**gam1) + ((L/L_c)**gam2))**(-1)
    p1 = p1 + tau*(np.log10(L) - 46)
    term3 = ((((1+z)/(1+(z_c*(L/10**48)**alpha)))**p1) + (((1+z)/(1+(z_c*(L/10**48)**alpha)))**p2))**-1
    
    mu_eff = mu + beta*(np.log10(L) - 46)
    norm_min = (gamma_min - mu_eff) / (sigma * np.sqrt(2))
    norm_max = (gamma_max - mu_eff) / (sigma * np.sqrt(2))
    
    gamma_integral = sigma * np.sqrt(2*np.pi) * 0.5 * (erf(norm_max) - erf(norm_min))
    
    return term1 * term2 * term3 * gamma_integral

def LDDE_BLL2(L,z, A=3.39*1e4*10**-13, L_c=0.28*10**48, gam1=0.27, gam2=1.86, z_c=1.34, p1=2.24, p2=-7.37, alpha=4.53e-2, mu=2.1, beta=6.46e-2, sigma=0.26,tau=4.92):
    
    gamma_min = 1.45
    gamma_max = 2.8
    
    term1 = (A / (np.log(10) * L))
    term2 = (((L/L_c)**gam1) + ((L/L_c)**gam2))**(-1)
    p1 = p1 + tau*(np.log10(L) - 46)
    term3 = ((((1+z)/(1+(z_c*(L/10**48)**alpha)))**p1) + (((1+z)/(1+(z_c*(L/10**48)**alpha)))**p2))**-1
    
    mu_eff = mu + beta*(np.log10(L) - 46)
    norm_min = (gamma_min - mu_eff) / (sigma * np.sqrt(2))
    norm_max = (gamma_max - mu_eff) / (sigma * np.sqrt(2))
    
    gamma_integral = sigma * np.sqrt(2*np.pi) * 0.5 * (erf(norm_max) - erf(norm_min))
    
    return term1 * term2 * term3 * gamma_integral

# Integrand for cumulative redshift distribution N(>z) calculation.

def lum_limits(nuLnu, LDDE, Lum_bin, i, n_bins, Lum_bin_band=None):

    if Lum_bin_band is None:
        off = bol_to_band_offset(nuLnu, LF_BAND[LDDE])
        Lum_bin_band = (Lum_bin[0] + off, Lum_bin[1] + off)

    lf_min, lf_max = LF_LOG_L_LIMITS[LDDE]
    is_bll = LDDE in (LDDE_BLL1, LDDE_BLL2)

    floor = Lum_bin_band[0] if (is_bll or i != 0) else -np.inf
    floor = max(floor, lf_min)
    ceil = lf_max if i == n_bins - 1 else min(Lum_bin_band[1], lf_max)
    return floor, ceil


def dN_dz(z, F_lim, E, LDDE, i, Lum_bin, nuLnu, n_bins, Lum_bin_band=None):

    if z <= 0:
        return 0.0

    floor, ceil = lum_limits(nuLnu, LDDE, Lum_bin, i, n_bins, Lum_bin_band)
    if floor >= ceil:
        return 0.0

    d_L_cm = d_L(z) * 3.085677581e24
    k = k_cross_band(nuLnu, z, E, LF_BAND[LDDE])
    log_L_min = max(np.log10(4 * np.pi * d_L_cm**2 * F_lim * k), floor)
    if log_L_min >= ceil:
        return 0.0

    def integrand(log_L):
        L = 10**log_L
        return L * np.log(10) * LDDE(L, z)

    lum_integral = quad(integrand, log_L_min, ceil, epsabs=1e-6, epsrel=1e-4)[0]
    return lum_integral * dVdz_dOmega(z)

# Integrand for cumulative source counts N(>S) calculation.

LF_BAND = {LDDE1: (0.014, 0.195), 
           LDDE3: (0.014, 0.195), 
           LDDE2: (1e2, 1e6), 
           LDDE_BLL1: (1e2, 1e5), 
           LDDE_BLL2: (1e2, 1e5)}

BOL_BAND = (0.014, 1e6)   # MeV: band the Lum_bins were computed in (14 keV – 1 TeV)

# Native luminosity limits of each LF (log10 erg/s, in that LF's own band)
LF_LOG_L_LIMITS = {
    LDDE1:     (np.log10(8e43), 50.0),             # Toda+20, 14–195 keV
    LDDE3:     (43, 50.0),             # Marcotulli+22: check paper for L_min
    LDDE2:     (np.log10(2.9e43), np.log10(7.3e48)), # Rajguru+25: check paper for L_min
    LDDE_BLL1: (np.log10(7e43), 52.0),             # Ajello+14, 0.1–100 GeV
    LDDE_BLL2: (np.log10(7e43), 52.0),
}

def band_lum(nuLnu, band, n=1000):

    E = np.logspace(np.log10(band[0]), np.log10(band[1]), n)
    return np.trapz(nuLnu(E), np.log(E))

def bol_to_band_offset(nuLnu, band):

    return np.log10(band_lum(nuLnu, band) / band_lum(nuLnu, BOL_BAND))

def convert_edges(log_edges_bol, templates, band):

    log_edges_bol = np.asarray(log_edges_bol, dtype=float)
    centers = 0.5 * (log_edges_bol[:-1] + log_edges_bol[1:])
    offsets = [bol_to_band_offset(t, band) for t in templates]
    edges_band = log_edges_bol + np.interp(log_edges_bol, centers, offsets)
    if not np.all(np.diff(edges_band) > 0):
        raise ValueError(f"Converted edges are not monotonic: {edges_band}")
    return edges_band


def N_S_integrand(nuLnu, LDDE, Energy, z_min, z_max, F_lim, Lum_bin, i, n_bins, Lum_bin_band=None):

    band = LF_BAND[LDDE]

    # Bolometric edges -> this LF's native band
    if Lum_bin_band is None:
        off = bol_to_band_offset(nuLnu, band)
        Lum_bin_band = (Lum_bin[0] + off, Lum_bin[1] + off)

    lf_min, lf_max = LF_LOG_L_LIMITS[LDDE]
    is_bll = LDDE in (LDDE_BLL1, LDDE_BLL2)

    # Lower edge: BLLs clamp every bin; FSRQs leave the lowest bin open down to the LF limit
    floor = Lum_bin_band[0] if (is_bll or i != 0) else -np.inf
    floor = max(floor, lf_min)

    # Upper edge: the top bin extends to the LF's own maximum
    ceil = lf_max if i == n_bins - 1 else min(Lum_bin_band[1], lf_max)

    if floor >= ceil:
        return lambda z: 0.0

    z_grid = np.linspace(z_min, z_max, 300)
    dL_grid = np.array([d_L(zz) for zz in z_grid])
    dL_interp = interp1d(z_grid, dL_grid, kind='cubic', fill_value='extrapolate')

    kcorr_grid = np.array([k_cross_band(nuLnu, zz, Energy, band) for zz in z_grid])
    kcorr_interp = interp1d(z_grid, kcorr_grid, kind='cubic', fill_value='extrapolate')

    def integrand_LDDE(log_L, z):
        L = 10**log_L
        return L * np.log(10) * LDDE(L, z) * dVdz_dOmega(z)

    def log_L_min_of_z(z):
        d_L_cm = dL_interp(z) * 3.085677581e24
        return max(np.log10(4*np.pi*d_L_cm**2 * F_lim * kcorr_interp(z)), floor)

    def inner_integral(z):
        lo = log_L_min_of_z(z)
        if lo >= ceil:
            return 0.0
        return quad(integrand_LDDE, lo, ceil, args=(z,), epsabs=1e-6, epsrel=1e-4)[0]

    return inner_integral
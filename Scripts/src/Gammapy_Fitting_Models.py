from astropy.table import Table
from gammapy.datasets import Datasets, FluxPointsDataset
from gammapy.estimators import FluxPoints
from gammapy.modeling import Fit
from gammapy.modeling.models import LogParabolaSpectralModel, SkyModel, SmoothBrokenPowerLawSpectralModel, PowerLawSpectralModel
from scipy.linalg import block_diag

import astropy.units as u
import numpy as np

def Flux_Err(alpha, beta, norm, ref, alpha_err, beta_err, norm_err, ref_err, E_unit=u.Unit('MeV')):
    def Flux(alpha, beta, norm, ref):
        E_peak = ref * np.exp((2 - alpha) / (2 * beta))
        log_ratio = np.log(E_peak / ref)
        Peak_Flux = E_peak**2 * norm * (E_peak / ref)**(-alpha - beta * log_ratio)
        return Peak_Flux

    Peak_Flux = Flux(alpha, beta, norm, ref)
    
    def Error(alpha, beta, norm, ref, alpha_err, beta_err, norm_err, ref_err, E_unit=u.Unit('MeV')):
        dFdalpha = (Flux(alpha + alpha_err, beta, norm, ref) - Flux(alpha - alpha_err, beta, norm, ref)) / (2 * alpha_err)
        dFdbeta  = (Flux(alpha, beta + beta_err, norm, ref) - Flux(alpha, beta - beta_err, norm, ref)) / (2 * beta_err)
        dFdN0    = (Flux(alpha, beta, norm + norm_err, ref) - Flux(alpha, beta, norm - norm_err, ref)) / (2 * norm_err)
        F_peak_err = np.sqrt((dFdalpha * alpha_err)**2 + (dFdbeta * beta_err)**2 + (dFdN0 * norm_err)**2) * E_unit**2 
        return F_peak_err
    
    F_peak_err = Error(alpha, beta, norm, ref, alpha_err, beta_err, norm_err, ref_err, E_unit)
    
    return Peak_Flux, F_peak_err.value

def Load_SED_Data(config, Spectral_Datasets):
    Catalog = Table.read(config['Catalog_dir'] + config['Catalog_Name'])
    
    source_names = Catalog[config['columns']['source_name']].tolist()
    source_class = Catalog[config['columns']['source_class']].tolist() 
    SED_class = Catalog[config['columns']['source_SED_class']].tolist()
    
    dataset_energy_bands = [Catalog[i + '_' + config['columns']['energy_bands']].tolist() for i in Spectral_Datasets]
    dataset_energy_band_err = [Catalog[i + '_' + config['columns']['energy_band_err']].tolist() for i in Spectral_Datasets]
    dataset_flux_bands = [Catalog[i + '_' + config['columns']['energy_flux']].tolist() for i in Spectral_Datasets]
    dataset_flux_band_err = [Catalog[i + '_' + config['columns']['energy_flux_err']].tolist() for i in Spectral_Datasets]
    dataset_ul = [Catalog[i + '_' + config['columns']['is_ul_flag']] for i in Spectral_Datasets]
    dataset_mask = [[any(dataset_flux_bands[i][x]) for i in range(len(dataset_flux_bands))] for x in range(len(dataset_flux_bands[0]))]
    
    SED_data = {'Energy': dataset_energy_bands, 
                'Energy_Err': dataset_energy_band_err, 
                'Flux': dataset_flux_bands,
                'Flux_Err': dataset_flux_band_err,
                'is_ul': dataset_ul,
                'mask': dataset_mask}

    def join(data, mask):
        return [[x for sub, keep in zip(group, m) if keep for x in sub]
                for group, m in zip(zip(*data), mask)]

    def join_err(data, mask):
        return [[[x for sub, keep in zip(group, m) if keep for x in sub[k]] for k in range(2)]
                for group, m in zip(zip(*data), mask)]

    dataset_energy_bands_joined    = join(dataset_energy_bands, dataset_mask)
    dataset_energy_band_err_joined = join_err(dataset_energy_band_err, dataset_mask)
    dataset_flux_bands_joined      = join(dataset_flux_bands, dataset_mask)
    dataset_flux_band_err_joined   = join_err(dataset_flux_band_err, dataset_mask)
    dataset_ul_joined              = join(dataset_ul, dataset_mask)
        
    fluxpoints_table_stack = [Table([dataset_energy_bands_joined[i], dataset_flux_bands_joined[i], dataset_flux_band_err_joined[i][0], dataset_flux_band_err_joined[i][1], dataset_ul_joined[i]], 
                             names = ['e_ref', 'e2dnde', 'e2dnde_errn', 'e2dnde_errp', 'is_ul'], 
                             units={'e_ref': config['columns']['energy_units'], 'e2dnde': config['columns']['energy_flux_units'],'e2dnde_errn': config['columns']['energy_flux_units'], 'e2dnde_errp': config['columns']['energy_flux_units']}) 
                              for i in range(len(dataset_energy_bands_joined))]
    
    source_info = {'Names': source_names, 'Class': source_class, 'SED_Class': SED_class}
    
    return SED_data, fluxpoints_table_stack, source_info

def Fit_SED(config, source_info, fluxpoints_table):
    """if source_info['Names'] == 'B3 0133+388' or source_info['Names'] == 'PG 1553+113':
        fluxpoints_table = fluxpoints_table[:-1]
    
    elif source_info['Names'] == 'PKS 0723-008':
        fluxpoints_table = fluxpoints_table[:-5]"""
        
    if len([fluxpoints_table]) == 1:    
        fluxpoints_table = fluxpoints_table[:-3]
    
        flux_points = FluxPoints.from_table(fluxpoints_table, sed_type="e2dnde")
        dataset = FluxPointsDataset(data = flux_points, name = "Fermi")
        dataset_MeV = Datasets([dataset])
        Flux_ref = str(fluxpoints_table['e2dnde'].tolist()[0] / (fluxpoints_table['e_ref'].tolist()[0] ** 2)) + config['columns']['diff_flux_units']

        if config['fit_parameters']['model'] == 'Log Parabola':
            ddof = len(fluxpoints_table) - 2
            alpha_guess = config['fit_parameters'][f"{source_info['Class'].lower()}_alpha"]
            beta_guess  = config['fit_parameters'][f"{source_info['Class'].lower()}_beta"]
            
            model = LogParabolaSpectralModel(alpha=alpha_guess, amplitude=Flux_ref, reference=str(fluxpoints_table['e_ref'].tolist()[0]) + config['columns']['energy_units'], beta=beta_guess)
            skymodel = SkyModel(spectral_model=model, name="j1507-lp")
            dataset_MeV.models = skymodel
            fitter = Fit()

            result_log_parabola = fitter.run(datasets=dataset_MeV)
            
            if model.beta.value >= 0:
                E_peak = model.reference.value*np.exp((2-model.alpha.value)/(2*model.beta.value))
                E_peak_err = E_peak * np.sqrt((model.reference.error / model.reference.value)**2 + (model.alpha.error / (2 * model.beta.value))**2 + (((2 - model.alpha.value) * model.beta.error) / (2 * model.beta.value**2))**2)
                
                model_params = [model.alpha.value, model.beta.value, model.amplitude.value, model.reference.value]
                model_errors = [model.alpha.error, model.beta.error, model.amplitude.error, 0]
                
                IC_peak_flux, F_peak_err = Flux_Err(*model_params, *model_errors)
                
            else:
                E_peak = 'None'
                E_peak_err = 'None'
                IC_peak_flux = 'None'
                F_peak_err = 'None'
            
            fit_params_table = Table([[source_info['Names']], [source_info['Class']], [source_info['SED_Class']],[model.reference.value], [model.amplitude.value * model.reference.value ** 2], [model.alpha.value], [model.alpha.error], [model.beta.value], [model.beta.error], [str(E_peak)], [str(E_peak_err)], [str(IC_peak_flux)], [str(F_peak_err)]], names=['Name', 'Class','SED_Class', 'E0','N0', 'Alpha', 'Alpha_Err', 'Beta', 'Beta_Err', 'IC_Peak_Energy', 'IC_Peak_Energy_Err','IC_Peak_Energy_Flux', 'IC_Peak_Energy_Flux_Err'])
            
        elif config['fit_parameters']['model'] == 'Smooth Broken Power Law':
            ddof = len(fluxpoints_table) - 3
            
            Catalog = Table.read(config['Catalog_dir'] + config['Catalog_Name'])
            Catalog_Entry = Catalog[[x == source_info['Names'] for x in Catalog[config['columns']['source_name']]]]
            index1_guess = float(Catalog_Entry[config['columns']['x_ray_index']])
            index2_guess = float(Catalog_Entry[config['columns']['gamma_ray_index']])
            beta_guess = config['fit_parameters']['curvature']
            e_break_guess = config['fit_parameters']['break_energy'] * u.Unit(config['columns']['energy_units'])
            
            model = SmoothBrokenPowerLawSpectralModel(amplitude=Flux_ref, index1=index1_guess, index2=index2_guess, ebreak=e_break_guess, beta=beta_guess, reference=str(fluxpoints_table['e_ref'].tolist()[0]) + config['columns']['energy_units'])

            skymodel = SkyModel(spectral_model=model, name="j1507-sbpl")
            dataset_MeV.models = skymodel
            fitter = Fit()
            
            result_SBPL = fitter.run(datasets=dataset_MeV)
            
            Break_Flux = (float(model.ebreak.value) * u.Unit(config['columns']['energy_units']))**2 * model(float(model.ebreak.value) * u.Unit(config['columns']['energy_units']))
            
            fit_params_table = Table([[source_info['Names']], [source_info['Class']], [source_info['SED_Class']], [model.reference.value], [model.amplitude.value * model.reference.value ** 2], [model.index1.value], [model.index1.error], [model.index2.value], [model.index2.error], [model.ebreak.value], [model.ebreak.error], [Break_Flux]], names=['Name', 'Class','SED_Class', 'E0','N0', 'X_Ray_Index', 'X_Ray_Index_Err', 'Gamma_Ray_Index', 'Gamma_Ray_Index_Err', 'Break_Energy', 'Break_Energy_Err','Break_Energy_Flux'])
            
    if len(fluxpoints_table) == 2:
        fluxpoints_table1 = fluxpoints_table[0]
        fluxpoints_table2 = fluxpoints_table[1]

        flux_points1 = FluxPoints.from_table(fluxpoints_table1, sed_type="e2dnde")
        dataset1 = FluxPointsDataset(data = flux_points1, name = "Swift")
        dataset_MeV1 = Datasets([dataset1])
        
        flux_points2 = FluxPoints.from_table(fluxpoints_table2, sed_type="e2dnde")
        dataset2 = FluxPointsDataset(data = flux_points2, name = "Fermi")
        dataset_MeV2 = Datasets([dataset2])
        
        Flux_ref1 = str(fluxpoints_table1['e2dnde'].tolist()[0] / (fluxpoints_table1['e_ref'].tolist()[0] ** 2)) + config['columns']['diff_flux_units']
        Flux_ref2 = str(fluxpoints_table2['e2dnde'].tolist()[0] / (fluxpoints_table2['e_ref'].tolist()[0] ** 2)) + config['columns']['diff_flux_units']
        
        if config['fit_parameters']['model'] == 'Double Log Parabola':
            Catalog = Table.read(config['Catalog_dir'] + config['Catalog_Name'])
            Catalog_Entry = Catalog[[x == source_info['Names'] for x in Catalog[config['columns']['source_name']]]]
            ddof = len(fluxpoints_table1) + len(fluxpoints_table2) - 6
            
            alpha_guess1 = float(Catalog_Entry[config['columns']['x_ray_index']])
            alpha_guess2 = float(Catalog_Entry[config['columns']['gamma_ray_index']])
            beta_guess1 = config['fit_parameters']['curvature']
            beta_guess2 = config['fit_parameters']['curvature']
            
            model1 = PowerLawSpectralModel(alpha=alpha_guess1, amplitude=Flux_ref1, reference=str(fluxpoints_table1['e_ref'].tolist()[0]) + config['columns']['energy_units'])
            model2 = LogParabolaSpectralModel(alpha=alpha_guess2, amplitude=Flux_ref2, reference=str(fluxpoints_table2['e_ref'].tolist()[0]) + config['columns']['energy_units'], beta=beta_guess2)
            
            name = source_info['Names']
            dataset_MeV1[0]._name = f"{name}-xray"     
            dataset_MeV2[0]._name = f"{name}-gamma"

            skymodel1 = SkyModel(spectral_model=model1, name=f"{name}-lp1", datasets_names=[dataset_MeV1[0].name])
            skymodel2 = SkyModel(spectral_model=model2, name=f"{name}-lp2", datasets_names=[dataset_MeV2[0].name])
            
            dataset_MeV1.models = skymodel1
            dataset_MeV2.models = skymodel2
            
            dataset_MeV = Datasets([*dataset_MeV1, *dataset_MeV2])
            
            fitter = Fit()
            result1 = fitter.run(datasets=dataset_MeV1)
            result2 = fitter.run(datasets=dataset_MeV2)
        
            model = model1 + model2
            model.covariance = block_diag(model1.covariance.data, model2.covariance.data)
            
            fit_params_table = Table([[source_info['Names']], [source_info['Class']], [source_info['SED_Class']], [model1.reference.value], [model1.amplitude.value * model1.reference.value ** 2], [model1.index.value], [model1.index.error], [model2.reference.value], [model2.amplitude.value * model2.reference.value ** 2], [model2.alpha.value], [model2.alpha.error], [model2.beta.value], [model2.beta.error]], names=['Name', 'Class','SED_Class', 'E0_1','N0_1', 'Alpha_1', 'Alpha_Err_1', 'E0_2','N0_2', 'Alpha_2', 'Alpha_Err_2', 'Beta_2', 'Beta_Err_2'])
            
    chi2 = dataset_MeV.stat_sum() / ddof
    print(chi2)
        
    integral_energy_flux_err = model.energy_flux_error(energy_min=0.1 * u.Unit(config['columns']['energy_units']), energy_max=100 * u.Unit(config['columns']['energy_units']), epsilon=0.0001)
    
    MeV_Select_Energies = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    E2dnde = [E**2 * model.evaluate_error(E * u.Unit(config['columns']['energy_units']))[0].value for E in MeV_Select_Energies]
    E2dnde_Err = [E**2 * model.evaluate_error(E * u.Unit(config['columns']['energy_units']))[1].value for E in MeV_Select_Energies]
    
    'Total_MeV_Flux','Total_MeV_Flux_Err','Flux_MeV_GRAMS', 'Flux_Err_MeV_GRAMS', 'Chi2'
    
    fit_params_table['Total_MeV_Flux'] = [integral_energy_flux_err[0]]
    fit_params_table['Total_MeV_Flux_Err'] = [integral_energy_flux_err[1]]
    fit_params_table['Flux_MeV_GRAMS'] = [E2dnde]
    fit_params_table['Flux_Err_MeV_GRAMS'] = [E2dnde_Err]
    fit_params_table['Chi2'] = [chi2]
        
    return model, fit_params_table
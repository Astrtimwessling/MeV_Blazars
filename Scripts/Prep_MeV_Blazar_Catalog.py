import numpy as np

from astropy.table import Table

catalog_dir = "/home/alab_student/Tim/Projects/MeV_Blazars/Data/"

# Import Catalogs

Cross_Match_Catalog = Table.read(catalog_dir + 'cross_match_updated.fits')
Swift_157m_Catalog = Table.read(catalog_dir + "Swift_BAT_157m_Catalog_FITS.fits")
Fermi_LAT_4FGL_DR4 = Table.read(catalog_dir + '4FGLDR4.fit', hdu=1)
Fermi_LAC_DR3 = Table.read(catalog_dir + "Fermi_LAC_DR3.fits")
Fermi_2FLE_Catalog = Table.read(catalog_dir + "2FLE.fits")

# Apply Firm Blazar Mask to Cross-Matched Catalog

Firm_Blazar_Mask = [x in ['BCU', 'BLL','FSRQ','fsrq','bll','bcu'] and y in ['BZQ','BZB','BZG','BZU', 'Beamed AGN', 'FSRQ', 'BZQ/Lense'] for x,y in zip(Cross_Match_Catalog['fermi_category_type'].tolist(), Cross_Match_Catalog['bat_category_type'].tolist())]

Firmly_Cross_Matched_Blazars = Cross_Match_Catalog[Firm_Blazar_Mask]

# Extrapolate Extra Fermi-LAT Blazar Data

Fermi_Names = Firmly_Cross_Matched_Blazars['fermi_name_counterpart'].tolist()

fermi_redshifts = []
fermi_SED_classes = []
syn_peak_energies = []
syn_peak_flux = []
flux_peak_ratio = []
in_FLE = []
FLE_Energy = []
FLE_Energy_Err = []
FLE_Flux = []
FLE_Flux_Err = []
FLE_is_ul = []

for i in Fermi_Names:
    
    # Extrapolate information from 4FGL-DR4
    
    LAT_catalog_mask = (i.ljust(28) == Fermi_LAT_4FGL_DR4['ASSOC1'])
    LAT_catalog_entry = Fermi_LAT_4FGL_DR4[LAT_catalog_mask]
    
    Flux_Ratio = (max(LAT_catalog_entry['Flux_History'].tolist()[0]) / np.mean(LAT_catalog_entry['Flux_History'].tolist()))
    flux_peak_ratio.append(Flux_Ratio)
    
    
    
    # Extrapolate information from 4FGL-DR3

    AGN_catalog_mask = (i == Fermi_LAC_DR3['ASSOC1'])
    AGN_catalog_entry = Fermi_LAC_DR3[AGN_catalog_mask]

    fermi_z = AGN_catalog_entry['Redshift'].tolist()
    if fermi_z == [] or fermi_z == [-np.inf]:
        fermi_z = ['None']
        fermi_redshifts.append(fermi_z[0])
    else:
        fermi_redshifts.append(fermi_z[0])

    fermi_SED_class = AGN_catalog_entry['SED_class'].tolist()
    if fermi_SED_class == [] or fermi_SED_class == ['']:
        fermi_SED_class = ['None'] 
        fermi_SED_classes.append(fermi_SED_class[0])
    else:
        fermi_SED_classes.append(fermi_SED_class[0])

    nu_syn = AGN_catalog_entry['nu_syn'].tolist() # Hz
    if nu_syn == [] or nu_syn == [0.0]:
        nu_syn = ['None']
        syn_peak_energies.append(nu_syn[0])
    else:
        nu_syn = [nu_syn[0] * 4.135667696e-21] # MeV
        syn_peak_energies.append(nu_syn[0])

    nuFnu_syn = AGN_catalog_entry['nuFnu_syn'].tolist() # erg / (cm^2 / s)
    if nuFnu_syn == [] or nuFnu_syn == [0.0]:
        nuFnu_syn = ['None']
        syn_peak_flux.append(nuFnu_syn[0])
    else:
        nuFnu_syn = [nuFnu_syn[0] * 624.151]
        syn_peak_flux.append(nuFnu_syn[0])
        
    # Extrapolate information from 2FLE
    
    FLE_Mask = [i == x or i == y for x,y in zip(Fermi_2FLE_Catalog['ASSOC1'].tolist(), Fermi_2FLE_Catalog['ASSOC2'].tolist())]
    FLE_Entry = Fermi_2FLE_Catalog[FLE_Mask]
    
    FLE_Energy_Bands = [29.3, 63.2, 136.2]
    FLE_Energy_Bins = [(20, 43.1), (43.1, 92.8), (92.8, 200)]
    FLE_Energy_Band_Err = [[x-y[0] for x,y in list(zip(FLE_Energy_Bands, FLE_Energy_Bins))], [y[1]-x for x,y in list(zip(FLE_Energy_Bands, FLE_Energy_Bins))]]
    
    if any(FLE_Mask) and (FLE_Entry['ASSOC2'].tolist() == FLE_Entry['ASSOC1'].tolist()):
            in_FLE.append(1)
            
            FLE_Flux_Band = FLE_Entry['Flux_Density_Band'].tolist()[0]
            FLE_Flux_Band = [(FLE_Flux_Band[j] * (FLE_Energy_Bands[j]**2))  for j in range(len(FLE_Flux_Band))]
            FLE_Flux_Band_Err = [[0 if list(x)[y] == None else (list(x)[y] * (FLE_Energy_Bands[y]**2)) for y in range(len(list(x)))] for x in (zip(*FLE_Entry['Unc_Flux_Density_Band'].tolist()[0]))]
            
            FLE_Energy.append(FLE_Energy_Bands)
            FLE_Energy_Err.append(FLE_Energy_Band_Err)
            FLE_Flux.append(FLE_Flux_Band)
            FLE_Flux_Err.append(FLE_Flux_Band_Err)
            
            FLE_TS_Band = FLE_Entry['TS_Band'].tolist()[0]
            FLE_ul = [True if FLE_TS_Band[j] < 25 else False for j in range(len(FLE_TS_Band))]
            FLE_is_ul.append(FLE_ul)
    
    else:
        in_FLE.append(0)
        FLE_Energy.append([np.nan, np.nan, np.nan])
        FLE_Energy_Err.append([[np.nan, np.nan, np.nan],[np.nan, np.nan, np.nan]])
        FLE_Flux.append([np.nan, np.nan, np.nan])
        FLE_Flux_Err.append([[np.nan, np.nan, np.nan],[np.nan, np.nan, np.nan]])
        FLE_is_ul.append([False, False, False])
    
print(len([x for x in in_FLE if x == 1]))
        
# Extrapolate extra Swift-BAT Blazar Data
        
Swift_names = Firmly_Cross_Matched_Blazars['bat_name_counterpart'].tolist()

Swift_Luminosity = []
Swift_Redshift = []

for i in Swift_names:

    Swift_catalog_mask = (i == Swift_157m_Catalog['COUNTERPART_NAME'])
    Swift_catalog_entry = Swift_157m_Catalog[Swift_catalog_mask]

    swift_lum = Swift_catalog_entry['LUM'].tolist()
    if swift_lum == ['NA'] or swift_lum == []:
        swift_lum = ['None']
        Swift_Luminosity.append(swift_lum[0])
    else:
        swift_lum = [float(swift_lum[0])]
        Swift_Luminosity.append(swift_lum[0])

    swift_z = Swift_catalog_entry['REDSHIFT'].tolist()
    if swift_z == ['NA'] or swift_z == []:
        swift_z = ['None']
        Swift_Redshift.append(swift_z[0])
    else:
        swift_z = [float(swift_z[0])]
        Swift_Redshift.append(swift_z[0])
        
# Import Selected Columns from Cross-Matched Catalog
        
Imported_Colnames = ['flag', 'fermi_category_type', 'bat_category_type', 'bat_pindex', 'bat_pindex_errm', 'bat_pindex_errp', 'fermi_pindex_PL', 'fermi_pindex_PL_err','bat_flux', 'bat_flux_errm', 'bat_flux_errp', 'fermi_flux', 'fermi_flux_err', 'Energy', 'Energy_Flux', 'Energy_Flux_Err', 'fermi_ra', 'fermi_dec', 'bat_ra', 'bat_dec']
Imported_Columns = [Firmly_Cross_Matched_Blazars[x].tolist() for x in Imported_Colnames]

Fermi_pindex_err = ['None' if i is None else i for i in Imported_Columns[7]]
Swift_pIndex_err = list(zip(Imported_Columns[4], Imported_Columns[5]))
Swift_Flux_err = list(zip(Imported_Columns[9], Imported_Columns[10]))

Swift_Energy_Bands = [x[:8] for x in Imported_Columns[13]]
Swift_Energy_Bins = [(14,20),(20,24),(24,35),(35,50),(50,75),(75,100),(100,150),(150,195)]
Swift_Energy_Err_Bands = [np.array([x-(y[0]*0.001) for x,y in list(zip(Swift_Energy_Bands[0], Swift_Energy_Bins))]), np.array([(y[1]*0.001)-x for x,y in list(zip(Swift_Energy_Bands[0], Swift_Energy_Bins))])]
Swift_Energy_Err_Bands = [Swift_Energy_Err_Bands for x in range(len(Swift_Energy_Bands))]

Fermi_Energy_Bands = [x[8:] for x in Imported_Columns[13]]
Fermi_Energy_Bins = [(0.05,0.1),(0.1,0.3),(0.3,1),(1,3),(3,10),(10,30),(30,100),(100,1000)]
Fermi_Energy_Err_Bands = [np.array([x-(y[0]*1000) for x,y in list(zip(Fermi_Energy_Bands[0], Fermi_Energy_Bins))]), np.array([(y[1]*1000)-x for x,y in list(zip(Fermi_Energy_Bands[0], Fermi_Energy_Bins))])]
Fermi_Energy_Err_Bands = [Fermi_Energy_Err_Bands for x in range(len(Fermi_Energy_Bands))]

Swift_Flux_Bands = [x[:8] for x in Imported_Columns[14]]
Fermi_Flux_Bands = [x[8:] for x in Imported_Columns[14]]

Swift_Flux_Err_Bands = [[x[0][:8], x[1][:8]] for x in Imported_Columns[15]]
Fermi_Flux_Err_Bands = [[x[0][8:], x[1][8:]] for x in Imported_Columns[15]]

Swift_is_ul = [[f < 0 or e == 0 for f, e in zip(x,y[0])] for x,y in zip(Swift_Flux_Bands, Swift_Flux_Err_Bands)]
Fermi_is_ul = [[f < 0 or e == 0 for f, e in zip(x,y[0])] for x,y in zip(Fermi_Flux_Bands, Fermi_Flux_Err_Bands)]

catalog_id = list(range(1, len(Firmly_Cross_Matched_Blazars)+1))

# Assemble!

MeV_Blazar_Catalog = Table([catalog_id, Imported_Columns[0], Fermi_Names, Swift_names, Imported_Columns[1], Imported_Columns[2], fermi_SED_classes, Imported_Columns[16], Imported_Columns[17], Imported_Columns[18], Imported_Columns[19], fermi_redshifts, Swift_Redshift, Imported_Columns[6], Fermi_pindex_err,  Imported_Columns[3], Swift_pIndex_err,  Imported_Columns[11], Imported_Columns[12], Imported_Columns[8], Swift_Flux_err, Swift_Luminosity, flux_peak_ratio, syn_peak_energies, syn_peak_flux, Swift_Energy_Bands, Swift_Energy_Err_Bands, Swift_Flux_Bands, Swift_Flux_Err_Bands, Swift_is_ul, Fermi_Energy_Bands, Fermi_Energy_Err_Bands, Fermi_Flux_Bands, Fermi_Flux_Err_Bands, Fermi_is_ul, in_FLE, FLE_Energy, FLE_Energy_Err, FLE_Flux, FLE_Flux_Err, FLE_is_ul], names = ['id','Match_Flag', 'Fermi_Counterpart_Name', 'Swift_Counterpart_Name', 'Fermi_Type', 'Swift_Type', 'SED_Class', 'Fermi_RA', 'Fermi_DEC','Swift_RA', 'Swift_DEC', 'Fermi_Redshift', 'Swift_Redshift', 'Fermi_Photon_Index', 'Fermi_Photon_Index_Err', 'Swift_Photon_Index', 'Swift_Photon_Index_Err', 'Fermi_Flux', 'Fermi_Flux_err', 'Swift_Flux', 'Swift_Flux_err', 'Log_Swift_Luminosity', 'Flux_Ratio', 'Syn_Peak_Energy', 'Syn_Peak_Flux', 'Swift_Energy_Bands', 'Swift_Energy_Band_Err', 'Swift_Energy_Flux_Bands', 'Swift_Energy_Flux_Band_Err', 'Swift_is_ul', 'Fermi_Energy_Bands', 'Fermi_Energy_Band_Err', 'Fermi_Energy_Flux_Bands', 'Fermi_Energy_Flux_Band_Err', 'Fermi_is_ul', 'In_2FLE', '2FLE_Energy_Bands', '2FLE_Energy_Band_Err', '2FLE_Energy_Flux_Bands', '2FLE_Energy_Flux_Band_Err', '2FLE_is_ul'])

MeV_Blazar_Catalog['Fermi_RA'].unit = 'deg'
MeV_Blazar_Catalog['Fermi_DEC'].unit = 'deg'
MeV_Blazar_Catalog['Swift_RA'].unit = 'deg'
MeV_Blazar_Catalog['Swift_DEC'].unit = 'deg'
MeV_Blazar_Catalog['Log_Swift_Luminosity'].unit = 'erg s-1'
MeV_Blazar_Catalog['Syn_Peak_Energy'].unit = 'MeV'
MeV_Blazar_Catalog['Syn_Peak_Flux'].unit = 'MeV / (cm^2 s)'
MeV_Blazar_Catalog['Swift_Energy_Bands'].unit = 'MeV'
MeV_Blazar_Catalog['Swift_Energy_Band_Err'].unit = 'MeV'
MeV_Blazar_Catalog['Swift_Energy_Flux_Bands'].unit = 'MeV / (cm^2 s)'
MeV_Blazar_Catalog['Swift_Energy_Flux_Band_Err'].unit = 'MeV / (cm^2 s)'
MeV_Blazar_Catalog['Fermi_Energy_Bands'].unit = 'MeV'
MeV_Blazar_Catalog['Fermi_Energy_Band_Err'].unit = 'MeV'
MeV_Blazar_Catalog['Fermi_Energy_Flux_Bands'].unit = 'MeV / (cm^2 s)'
MeV_Blazar_Catalog['Fermi_Energy_Flux_Band_Err'].unit = 'MeV / (cm^2 s)'
MeV_Blazar_Catalog['2FLE_Energy_Bands'].unit = 'MeV'
MeV_Blazar_Catalog['2FLE_Energy_Band_Err'].unit = 'MeV'
MeV_Blazar_Catalog['2FLE_Energy_Flux_Bands'].unit = 'MeV / (cm^2 s)'
MeV_Blazar_Catalog['2FLE_Energy_Flux_Band_Err'].unit = 'MeV / (cm^2 s)'

MeV_Blazar_Catalog.write(catalog_dir + 'MeV_Blazar_Catalog_v2.fits', overwrite=True)
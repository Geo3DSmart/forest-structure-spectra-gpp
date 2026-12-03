"""Manuscript predictor definitions and site order."""

from __future__ import annotations

TARGET = "gpp_value"
SITE_COLUMN = "site"
REGION_COLUMN = "region"

US_SITES = ["ABBY", "BONA", "DEJU", "JERC", "RMNP", "TALL"]
CHINA_SITES = ["HEBEI", "JIANGXI"]

RF_SC_VARIABLES = [
    "Topo_Hmean",
    "Topo_P25",
    "Topo_P50",
    "Topo_P75",
    "Topo_Int_Mean",
    "Topo_Rugosity",
    "VCI_Entropy",
    "Topo_LPI",
    "Topo_CV_VAP",
    "Topo_V",
    "Topo_S",
    "Topo_TP",
    "Topo_Cs",
    "Gap_Lambda",
    "Gap_R_Index",
]

RF_SV_VARIABLES = [
    "CI_Mean",
    "PRI_Mean",
    "NDVI_Mean",
    "CCI_Mean",
    "EVI_Mean",
    "SIF_Mean",
    "NDRE_Mean",
    "GRVI_Mean",
    "REP_Mean",
    "NDWI_Mean",
    "Spectral_SD_Mean",
]

RF_FEATURE_SETS = {
    "SC": RF_SC_VARIABLES,
    "SV": RF_SV_VARIABLES,
    "SC+SV": RF_SC_VARIABLES + RF_SV_VARIABLES,
}

RF_ECOLOGICAL_GROUPS = {
    "SC_height": [
        "Topo_Hmean",
        "Topo_P25",
        "Topo_P50",
        "Topo_P75",
        "Topo_Int_Mean",
    ],
    "SC_internal_heterogeneity": [
        "Topo_Rugosity",
        "VCI_Entropy",
        "Topo_LPI",
        "Topo_CV_VAP",
    ],
    "SC_gap_spatial": [
        "Topo_V",
        "Topo_S",
        "Topo_TP",
        "Topo_Cs",
        "Gap_Lambda",
        "Gap_R_Index",
    ],
    "SV_physiological_proxies": [
        "CI_Mean",
        "PRI_Mean",
        "NDVI_Mean",
        "CCI_Mean",
        "EVI_Mean",
        "SIF_Mean",
    ],
    "SV_condition_variability": [
        "NDRE_Mean",
        "GRVI_Mean",
        "REP_Mean",
        "NDWI_Mean",
        "Spectral_SD_Mean",
    ],
}

# SEM candidates match manuscript Table 1. SIF is used in RF but excluded here.
SEM_SC_GROUPS = {
    "SC_Height": [
        "Topo_Hmean",
        "Topo_P25",
        "Topo_P50",
        "Topo_P75",
        "Topo_Int_Mean",
    ],
    "SC_InternalHeterogeneity": [
        "Topo_Rugosity",
        "VCI_Entropy",
        "Topo_LPI",
        "Topo_CV_VAP",
    ],
    "SC_GapSpatial": [
        "Topo_V",
        "Topo_S",
        "Topo_Chi",
        "Topo_TP",
        "Topo_Cs",
        "Gap_Lambda",
        "Gap_R_Index",
    ],
}

SEM_SV_GROUPS = {
    "SV_Physiology": [
        "CI_Mean",
        "PRI_Mean",
        "NDVI_Mean",
        "CCI_Mean",
        "EVI_Mean",
    ],
    "SV_Condition": [
        "NDRE_Mean",
        "GRVI_Mean",
        "REP_Mean",
        "NDWI_Mean",
        "Spectral_SD_Mean",
    ],
}


def sem_candidate_variables() -> list[str]:
    """Return unique SEM candidates in manuscript order."""

    return list(
        dict.fromkeys(
            variable
            for group in ({**SEM_SC_GROUPS, **SEM_SV_GROUPS}).values()
            for variable in group
        )
    )

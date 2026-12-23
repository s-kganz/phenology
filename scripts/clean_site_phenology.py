import pandas as pd
import numpy as np
from skimage.filters import threshold_otsu
from src.const import WATER_YEAR_START_YDAY

META = pd.read_parquet("data_working/phenocam_site_in_usa.parquet")
PHENO = pd.read_parquet("data_working/phenocam_site_in_usa_phenology.parquet")
GCC_FIELD = "gcc_90"
TRANSITION_UNCRT_MAX = 30 # days
OUTPUT = "data_working/phenocam_site_in_usa_phenology_clean.parquet"


if __name__ == "__main__":
    # Select greenness field
    pheno_clean = PHENO.query(f"gcc_value == '{GCC_FIELD}'")

    # Convert date columns to date dtype
    date_columns = list(filter(lambda x: x.startswith("transition_"), pheno_clean.columns))
    pheno_clean[date_columns] = pheno_clean[date_columns].apply(pd.to_datetime)

    # Determine phenology year of each transition - our goal is for each rise/fall
    # cycle to fit within the start of a water-year and the end of the corresponding
    # calendar year (i.e. Sep 21 YYYY -> Dec 31 (YYYY+1)). These periods overlap from
    # year to year, so to make them fit better we put senescences in the calendar year
    # (Oct 30 YYYY becomes YYYY) and greenups in the water year (Oct 30 YYYY becomes YYYY+1).
    transition_water_year = pheno_clean["transition_50"].dt.year + (pheno_clean["transition_50"].dt.day_of_year > WATER_YEAR_START_YDAY)
    transition_cal_year   = pheno_clean["transition_50"].dt.year
    
    pheno_clean = pheno_clean.assign(
        transition_year = lambda x: np.where(x.direction == "rising", transition_water_year, transition_cal_year)
    )

    # Determine which sites have a multimodal transition distribution
    greenups_per_year = (
        pheno_clean
        .query("direction == 'rising'")
        .groupby(["site", "transition_year", "veg_type", "roi_id"])
        ["transition_50"]
        .size()
    )

    prop_multi_cycle = (
        greenups_per_year
        .groupby("site")
        .agg(lambda x: (x > 1).mean())
    )

    multi_modal_sites = prop_multi_cycle[prop_multi_cycle > 0].index

    pheno_clean["is_multimodal"] = pheno_clean["site"].isin(multi_modal_sites)

    # Due to how we define transition years, the transition DOY is the # of days
    # since Sep 21 of the transition year.
    start_of_transition_year = pd.to_datetime(
        pheno_clean["transition_year"].map(lambda x: f"{x-1}-09-21")
    )
    transition_doy = (pheno_clean["transition_50"] - start_of_transition_year).dt.days

    rise_threshold = threshold_otsu(
        transition_doy[
            (pheno_clean.direction == "rising") &
            (pheno_clean.is_multimodal)
        ].to_numpy()
    )

    fall_threshold = threshold_otsu(
        transition_doy[
            (pheno_clean.direction == "falling") &
            (pheno_clean.is_multimodal)
        ].to_numpy()
    )

    print(f"# multimodal sites: {multi_modal_sites.size}")
    print(f"({", ".join(multi_modal_sites)})")
    print(f"Rising threshold DOY: {rise_threshold}")
    print(f"Falling threshold DOY: {fall_threshold}")

    pheno_clean = pheno_clean[
        (~pheno_clean.is_multimodal) |
        ((pheno_clean.direction == "rising") & (transition_doy <= rise_threshold)) |
        ((pheno_clean.direction == "falling") & (transition_doy >= fall_threshold))
    ]

    # Exclude transition dates with high uncertainty
    pheno_clean["transition_50_uncrt_days"] = (
        (pheno_clean["transition_50_upper_ci"] - pheno_clean["transition_50_lower_ci"]) /
        np.timedelta64(1, 'D')
    ).abs()

    pheno_clean = pheno_clean[
        pheno_clean["transition_50_uncrt_days"] < TRANSITION_UNCRT_MAX
    ]

    # Get DOY of transition dates
    yday_columns = list(map(lambda x: "doy_" + x, date_columns))

    for col in date_columns:
        new_col = "doy_"+col
        pheno_clean[new_col] = pheno_clean[col].dt.dayofyear

    # Calculate slopes
    pheno_clean = pheno_clean.assign(
        # Relativize greenenss transitions for slope calculation
        rel_green_50=lambda x: np.minimum(1, (x.threshold_50 - x.min_gcc) / (x.max_gcc - x.min_gcc)),
        rel_green_10=lambda x: np.maximum(0, (x.threshold_10 - x.min_gcc) / (x.max_gcc - x.min_gcc)),
    )

    pheno_clean = pheno_clean.assign(
        transition_slope = lambda x: np.abs((np.log(2 * x.rel_green_50 / x.rel_green_10) - 1) / (x.doy_transition_50 - x.doy_transition_10))
    )

    # Save output
    pheno_clean.to_parquet(OUTPUT)
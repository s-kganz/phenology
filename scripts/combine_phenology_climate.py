'''
Generate a model-ready phenology/daily climate dataset
for model-fitting scripts.
'''

import pandas as pd 
import numpy as np
from src.const import WATER_YEAR_START_YDAY

DAILY_WEATHER_VARS = ["tavg", "tmin", "prcp"]

def daymet_long_to_timeseries(daily_climate_rows: pd.DataFrame) -> pd.DataFrame:
    '''
    Convert a long (one row = one day) dataframe of Daymet data to a dataframe of
    annual time series (one row = one pheno-year). Weather variables become array types.
    '''
    daily_climate_timeseries = (
        daily_climate_rows
        .reset_index()
        .assign(
            water_year = lambda x: x.year + (x.yday > WATER_YEAR_START_YDAY),
            water_year_doy = lambda x: x.yday + np.where(x.yday > WATER_YEAR_START_YDAY, -WATER_YEAR_START_YDAY, 365 - WATER_YEAR_START_YDAY)
        )
        .sort_values([
            "site", 
            "water_year", 
            "water_year_doy"
        ])
        .groupby(
            [
                "site", 
                "water_year"
            ], 
            as_index=True
        )
        .apply(lambda g: pd.Series({
            var: g[var].values
            for var in DAILY_WEATHER_VARS
        }))
    ).reset_index()

    # Drop arrays that are not a full 365-day timeseries. This happens when using
    # the water-year calendar in 1980 since Daymet doesn't have any data before 1/1/80.
    has_full_arrays = daily_climate_timeseries[DAILY_WEATHER_VARS].map(lambda x: x.shape[0] == 365).all(axis=1)
    daily_climate_timeseries = daily_climate_timeseries[has_full_arrays]

    return daily_climate_timeseries

def combine_rising_falling_transitions(pheno: pd.DataFrame) -> pd.DataFrame:
    '''
    Combine rising/falling transitions in phenocam dataset. This finds the next fall after each rise.
    '''
    # Select only the phenology columns we need and join to climate_arrays.
    target_columns = ["site", "transition_year", "soilwat_veg_type", "transition_50", "transition_50_uncrt_days"]
    
    pheno_rising = (
        pheno
        .query("direction == 'rising'")
        [target_columns]
        .copy()
        .sort_values("transition_50")
        .rename(columns=dict(transition_50="transition_50_rising"))
    )

    pheno_falling = (
        pheno
        .query("direction == 'falling'")
        [target_columns]
        .copy()
        .sort_values("transition_50")
        .rename(columns=dict(transition_50="transition_50_falling"))
    )

    pheno_merge = pd.merge_asof(
        pheno_rising,
        pheno_falling,
        by=target_columns[:3],
        left_on="transition_50_rising",
        right_on="transition_50_falling",
        suffixes=("_rising", "_falling"),
        direction="forward"
    )

    return pheno_merge

def subdf_to_windows(subdf: pd.DataFrame, min_window, **kwargs):
    '''
    Return windowed views of `subdf`.
    '''
    out_df = pd.DataFrame({
        var: pd.Series(
            [w.to_numpy()[WATER_YEAR_START_YDAY:] if len(w) == min_window else np.nan for w in subdf[var].rolling(**kwargs)]
        )
        for var in DAILY_WEATHER_VARS + ["year"]
    }).dropna()
    out_df = out_df.set_index(out_df.year.apply(np.max)).drop(columns="year")
    return out_df

if __name__ == "__main__":
    meta = pd.read_parquet("data_working/phenocam_site_in_usa.parquet")
    grass = pd.read_parquet("data_working/phenocam_site_in_usa_grass.parquet")
    pheno = pd.read_parquet("data_working/phenocam_site_in_usa_phenology_clean.parquet")
    daily_climate = pd.read_parquet("data_working/phenocam_site_in_usa_climate.parquet")

    pheno_cycle_climate = (
        daily_climate
            .reset_index()
            # Days since 1/1/1980. Daymet has no leap years, so we actually do not want to use datetime
            # tricks since those will incorrectly account for leap years.
            .assign(epoch_days=lambda x: (x.year - 1980) * 365 + x.yday)
            .sort_values("epoch_days")
            .groupby("site")
            .apply(lambda x: subdf_to_windows(x, min_window=730, window=730, step=365, min_periods=730, closed="left"))
    ).reset_index()
    
    pheno_paired = combine_rising_falling_transitions(pheno)

    # Calculate days since start of water year where the cycle ends
    transition_water_year = (
        pheno_paired["transition_50_rising"].dt.year + 
        (pheno_paired["transition_50_rising"].dt.day_of_year > WATER_YEAR_START_YDAY)
    )
    transition_water_year = pd.to_datetime(transition_water_year.map(lambda x: f"{x-1}-09-21"))

    # Drop cycles that span more than a 466 days after the start of the water year. Almost all of these
    # are cases where a falling transition was missed
    pheno_paired["transition_50_rising_dowy"] = (pheno_paired["transition_50_rising"] - transition_water_year).dt.days
    pheno_paired["transition_50_falling_dowy"] = (pheno_paired["transition_50_falling"] - transition_water_year).dt.days
    pheno_paired_subset = pheno_paired[pheno_paired["transition_50_falling_dowy"] < (2*365-WATER_YEAR_START_YDAY)]

    # Replace grass with C3/C4 type based on other metadata
    temp_pheno_merge = pd.merge(
        pheno_paired_subset,
        grass,
        left_on="site",
        right_index=True,
        how="left"
    )

    pheno_paired_subset["soilwat_veg_type"] = pheno_paired_subset["soilwat_veg_type"].where(
        pheno_paired_subset["soilwat_veg_type"] != "Grasses", 
        temp_pheno_merge["grass_types"]
    )

    # Combine phenology and climate datasets
    model_data = pheno_cycle_climate.merge(
        pheno_paired_subset,
        left_on=["site", "year"],
        right_on=["site", "transition_year"],
        how="inner"
    )

    # Save result
    model_data.to_parquet("data_working/phenocam_site_in_usa_phenology_dailyclimate_phenoyear.parquet")
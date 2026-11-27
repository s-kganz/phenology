'''
This file uses literature data to determine the dominant
photosynthesis pathway at grassland phenocam sites. The two sources
are:
 - a list of C3/C4 genera from https://nph.onlinelibrary.wiley.com/doi/pdf/10.1111/nph.12942
   (TODO update to a newer source?)
 - a map of C4 cover from https://zenodo.org/records/10516423
'''

import pandas as pd
import xarray as xr
import rioxarray 
import numpy as np
from matplotlib import pyplot as plt

SITE_IN_USA = pd.read_parquet("data_working/phenocam_site_in_usa.parquet")
OUTPUT = "data_working/phenocam_site_in_usa_grass.parquet"

GRASS_GENERA = pd.read_excel("data_in/nph12942-sup-0005-tables3.xls", skiprows=7)\
    .assign(genus = lambda x: x["Genus Authority"].str.split(" ", n=0).str[0].str.lower())

GRASS_MAP = (
    xr.open_dataset("data_in/C4_distribution_NUS_v2.2.nc")["C4_grass_area"]
    .mean(dim="years")
    .transpose("lat", "lon")
    .rename(lat="y", lon="x")
    .rio.write_crs(4326)
)

def categorize_grass_type(x: pd.Series):
    # x contains "C3", "C4", or NaN
    x = x.dropna()

    # If nothing left return NaN
    if x.empty:
        return pd.NA
    # If all non-NaNs are the same, conclude this is a
    # homogenous site
    elif x.eq(x.iloc[0]).all():
        return x.iloc[0]
    # There are both grass types present
    else:
        return "C3 grass|C4 grass"

if __name__ == "__main__":
    grass_sites = SITE_IN_USA[
        (SITE_IN_USA["primary_veg_type"] == "GR") |
        (SITE_IN_USA["secondary_veg_type"] == "GR")
    ].copy()
    
    # Parse genera from the dominant spp column
    grass_sites["genera"] = SITE_IN_USA["dominant_species"]\
        .fillna("")\
        .str.lower()\
        .str.split(", ")\
        .apply(lambda x: [s.split(" ")[0] for s in x])

    # Attempt lookup from grass PS pathways table
    grass_sites["grass_types"] = grass_sites["genera"].explode().map(
        GRASS_GENERA.set_index("genus")["Photosynthetic types"]
    ).groupby(level=0).agg(categorize_grass_type)

    # Manual fixes
    grass_sites.loc["kendall", "grass_types"] = 'C4'
    grass_sites.loc["sweetbriargrass", "grass_types"] = 'C4'
    grass_sites.loc["NEON.D03.DSNY.DP1.00042", "grass_types"] = 'C4'
    grass_sites.loc["NEON.D03.DSNY.DP1.00033", "grass_types"] = 'C4'
    grass_sites.loc["NEON.D11.OAES.DP1.00033", "grass_types"] = 'C4'
    grass_sites.loc["NEON.D11.OAES.DP1.00042", "grass_types"] = 'C4'
    grass_sites.loc["srg", "grass_types"] = 'C4'
    
    # Convert to human-readable veg type
    grass_sites["grass_types"] = grass_sites["grass_types"].astype(str)
    grass_sites["grass_types"] = grass_sites["grass_types"].map({
        "C3": "C3 grass",
        "C4": "C4 grass"
    })
    
    # Fill NAs with samples from C4 cover map
    sample_x = xr.DataArray(grass_sites["lon"], dims="sample")
    sample_y = xr.DataArray(grass_sites["lat"], dims="sample")
    # This is the % of *total grassland*. If this is NA, it implies
    # that the pixel is not predominantly a grassland. If there is grass
    # in tht location it is likely to just be C3
    c4_area_cover_sample = GRASS_MAP.sel(x=sample_x, y=sample_y, method="nearest")
    c4_area_cover_sample[np.isnan(c4_area_cover_sample)] = 0

    # plt.hist(c4_area_cover_sample.values[grass_sites["grass_types"].isnull()])
    # plt.savefig("c4_area_sample.png")

    # Map areal cover to a category
    # Don't have an explicit mixed category so we can blend the coefficients later
    c4_area_cover_labels = np.array(["C3 grass", "C3 grass|C4 grass", "C4 grass", "missing"])
    c4_area_cover_category = pd.Series(
        c4_area_cover_labels[np.digitize(c4_area_cover_sample, [20, 80, 100])],
        index=grass_sites.index
    )

    # Replace missing values from the spp classification with cover map categories
    grass_sites["grass_type_src"] = np.where(grass_sites["grass_types"].isnull(), "Luo et al", "Site spp")
    grass_sites["grass_types"] = grass_sites["grass_types"].fillna(c4_area_cover_category)
    grass_sites["grass_types"] = grass_sites["grass_types"].replace("missing", pd.NA)

    grass_sites[["grass_types", "grass_type_src"]].to_parquet(OUTPUT)

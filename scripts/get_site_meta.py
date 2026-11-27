import earthaccess
import pandas as pd
import geopandas as gpd
import numpy as np
import statistics
import shapely

earthaccess.login()

OUTPUT = "data_working/phenocam_site_meta.parquet"
OUTPUT_FILTERED = "data_working/phenocam_site_in_usa.parquet"
TARGET_VEG_TYPES = ["DB", "DN", "EB", "EN", "GR", "SH", "UN"]

# Get polygon for spatial filtering
# Canada, US, or Mexico but not Hawaii
CONUS = gpd.read_file("data_in/ne_10m_admin_1_states_provinces.shp")\
    .query("(iso_a2 == 'US' or iso_a2 == 'CA' or iso_a2 == 'MX') and name != 'Hawaii'")\
    .union_all()

GRASS = pd.read_excel("data_in/nph12942-sup-0005-tables3.xls", skiprows=7)\
    .assign(genus = lambda x: x["Genus Authority"].str.split(" ", n=0).str[0].str.lower())

with open("data_in/phenocam_sites_to_exclude.txt") as f:
    EXCLUDE = list(map(str.strip, f.readlines()))

def read_site_meta(f):
    return pd.read_json(f)["phenocam_site"].transpose()

if __name__ == "__main__":
    # Get metadata, possibly from earthdata
    try:
        site_meta = pd.read_parquet(OUTPUT)
        print("Found cached site metadata")
    except FileNotFoundError:
        print("Cached metadata not found!")
        print("Searching for granules")
        meta_granules = earthaccess.search_data(
            short_name="PhenoCam_V3_2389",
            granule_name="*meta.json"
        )
        print(f"Found {len(meta_granules)} granules")
        site_meta = pd.DataFrame(map(read_site_meta, earthaccess.open(meta_granules))).set_index("sitename")
        site_meta.to_parquet(OUTPUT)

    # Drop sites that are experimentally manipulated or heavily managed
    site_meta_filter = site_meta[~site_meta.index.isin(EXCLUDE)]
    print(f"After removing managed sites, {site_meta_filter.shape[0]} sites left")

    # Filter on veg type
    site_meta_filter = site_meta_filter[site_meta_filter.primary_veg_type.isin(TARGET_VEG_TYPES)]
    print(f"After vegetation filter, {site_meta_filter.shape[0]} sites left")

    # Convert to geodataframe for spatial filter to daymet
    site_meta_filter = gpd.GeoDataFrame(
        site_meta_filter,
        geometry=gpd.points_from_xy(site_meta_filter["lon"], site_meta_filter["lat"]),
        crs=4326
    ) 
    site_in_usa = site_meta_filter[site_meta_filter.within(CONUS)].copy()
    print(f"After CONUS filter, {site_in_usa.shape[0]} sites left")

    # Classify grass sites as C3/C4
    site_in_usa["genera"] = site_in_usa["dominant_species"]\
        .fillna("")\
        .str.lower()\
        .str.split(", ")\
        .apply(lambda x: [s.split(" ")[0] for s in x])

    # Diagnostic: site-years per veg type
    site_in_usa["site_years"] = (pd.to_datetime(site_in_usa["date_end"]) - pd.to_datetime(site_in_usa["date_start"])) / pd.Timedelta(days=365)

    print("Site-years per vegetation type")
    print(site_in_usa.groupby("primary_veg_type").agg({"site_years": "sum"})["site_years"].round())

    # The 'S' in US is not capitalized for some reason
    site_in_usa.loc["windriver", "flux_sitenames"] = "US-Wrc"
    # As far as I can tell the "forthcoming" flux site never happened
    site_in_usa.loc["bozeman", "flux_data"] = False
    site_in_usa.loc["bozeman", "flux_sitenames"] = ""

    # Save results
    site_in_usa.to_parquet(OUTPUT_FILTERED)

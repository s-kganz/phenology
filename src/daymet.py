import requests
import io
import pandas as pd
import numpy as np

# Number of days per month in Daymet. Because all years have 365 days
# in Daymet, February always has 29 days and December always
# has 30 days.
DAYMET_DAYS_PER_MONTH = np.array([
    31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 30
])

def extract_timeseries(start_year: int, end_year: int, lat: float, lon: float, vars: list[str]) -> pd.DataFrame:
    years_comma_sep = ",".join(map(str, range(start_year, end_year+1))) # inclusive
    vars_comma_sep  = ",".join(vars)
    request_url = f"https://daymet.ornl.gov/single-pixel/api/data?lat={lat}&lon={lon}&vars={vars_comma_sep}&years={years_comma_sep}"
    
    resp = requests.get(request_url)
    df = (
        pd.read_csv(io.StringIO(resp.text), skiprows=6).rename(
        columns={
            "prcp (mm/day)": "prcp",
            "tmax (deg c)": "tmax",
            "tmin (deg c)": "tmin", 	
            "vp (Pa)": "vp"
        }
        ).assign(
            tavg = lambda x: (x.tmax + x.tmin) / 2
        ).set_index(["year", "yday"])
    )
    
    return df


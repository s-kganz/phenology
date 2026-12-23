
rule all:
    input:
        "data_working/phenocam_site_in_usa_phenology_dailyclimate_calyear.parquet",
        "data_working/phenocam_site_in_usa_phenology_dailyclimate_wateryear.parquet"

rule combine_phenology_climate:
    input:
        "data_working/phenocam_site_in_usa_climate.parquet",
        "data_working/phenocam_site_in_usa_phenology_clean.parquet",
        "data_working/phenocam_site_in_usa_grass.parquet"
    output:
        "data_working/phenocam_site_in_usa_phenology_dailyclimate_phenoyear.parquet",
    script:
        "scripts/combine_phenology_climate.py"

rule get_site_meta:
    input:
    output:
        "data_working/phenocam_site_in_usa.parquet"
    script:
        "scripts/get_site_meta.py"

rule classify_site_grass:
    input:
        "data_working/phenocam_site_in_usa.parquet"
    output:
        "data_working/phenocam_site_in_usa_grass.parquet"
    script:
        "scripts/classify_site_grass.py"

rule get_site_climatology:
    input:
        "data_working/phenocam_site_in_usa.parquet"
    output:
        "data_working/phenocam_site_in_usa_climate.parquet"
    script:
        "scripts/get_site_climatology.py"

rule get_site_phenology:
    input:
        "data_working/phenocam_site_in_usa.parquet"
    output:
        "data_working/phenocam_site_in_usa_phenology.parquet"
    script:
        "scripts/get_site_phenology.py"

rule clean_site_phenology:
    input:
        "data_working/phenocam_site_in_usa_phenology.parquet"
    output:
        "data_working/phenocam_site_in_usa_phenology_clean.parquet"
    
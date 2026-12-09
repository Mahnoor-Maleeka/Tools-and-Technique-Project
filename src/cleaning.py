"""Data cleaning and validation pipeline for raw DfT Road Casualty datasets.

This module processes raw UK Department for Transport (DfT) road casualty data
by selecting relevant features, standardizing missing value codes, imputing
categorical nulls, extracting temporal features, and validating data integrity.

Module Constants:
    col_select (list[str]): Target columns retained from the raw dataset.
    selected_missing_codes (dict[str, list[int]]): Mapping of column names to
        numeric sentinel codes (per the DfT data guide) representing missing data.
    cate_col (list[str]): Categorical columns eligible for string casting and
        null imputation.
    UNKNOWN_LABEL (str): Default fallback string ("Unknown") used to impute
        missing categorical values.

Pipeline Functions:
    drop_unused_columns(df): Selects target columns and filters out rows where
        `collision_severity` is null.
    convert_missing_codes(df): Replaces domain-specific sentinel codes with `None`
        across both numerical and categorical columns.
   recode_not_at_junction(df): Recodes "Unknown" junction_control to "0" (not at
        junction) where junction_detail is "0". In the raw data 41,637 of the 46,139
        rows with junction_detail 0 have junction_control -1 and code 0 never
        appears there, so -1 mostly means "no junction", not "missing".
        second_road_class is deliberately left alone: only about 24% of its
        non-junction rows are Unknown, so the same reading is not supported

    fill_categorical_nulls(df): Casts categorical columns to strings and fills
        null values with `UNKNOWN_LABEL`.
    add_date_time_features(df, ...): Parses date and time strings to extract
        `month` and `hour` features, then drops the original raw columns.
    clean(df): Orchestrates the full transformation pipeline via `DataFrame.transform()`.
    assert_clean(df): Post-condition checks on the output of clean().
            Spark fails silently (a wrong date pattern gives nulls, a stale plan gives
            old values), so each check counts BAD rows and must come back as 0.
            All counts are computed in one Spark job, then reported together.
"""

from pyspark.sql import functions as F
### col_selection list and missing code dict 
### col list to select
col_select = ["collision_index","date","day_of_week",
        "time","first_road_class","road_type","speed_limit",
        "junction_detail","junction_control","second_road_class",
        "pedestrian_crossing","light_conditions","weather_conditions",
        "road_surface_conditions","special_conditions_at_site",
        "carriageway_hazards","urban_or_rural_area","trunk_road_flag","collision_severity"]
## missing code for col as from col desc
selected_missing_codes = {
    "first_road_class": [-1],
    "light_conditions": [-1],
    "trunk_road_flag": [-1],
    "road_type": [-1, 9],
    "speed_limit": [-1, 99],
    "weather_conditions": [-1, 9],
    "road_surface_conditions": [-1, 9],
    "special_conditions_at_site": [-1, 9],
    "junction_control": [-1, 9],
    "second_road_class": [-1, 9],
    "urban_or_rural_area": [-1, 3],
    "junction_detail": [-1,99],
    "pedestrian_crossing": [-1,99],
    "carriageway_hazards": [-1,99],
}
## categorical col 
cate_col = [ "day_of_week",
    "first_road_class",
    "road_type",
    "junction_detail",
    "junction_control",
    "second_road_class",
    "pedestrian_crossing",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "special_conditions_at_site",
    "carriageway_hazards",
    "urban_or_rural_area",
    "trunk_road_flag"]
UNKNOWN_LABEL = "Unknown"
NOT_AT_JUNCTION_COLS = ["junction_control"]
def drop_unused_columns(df):
    return (df.select(*col_select)
            .filter(F.col('collision_severity').isNotNull()))
def convert_missing_codes(df):
    return df.select([F.when(F.col(c).isin(selected_missing_codes[c]),F.lit(None)).otherwise(F.col(c)).alias(c) if c in selected_missing_codes else F.col(c) for c in df.columns])
def fill_categorical_nulls(df):
    return (df.select([F.col(c).cast("string").alias(c) if c in cate_col else F.col(c) for c  in df.columns]).fillna(UNKNOWN_LABEL,subset=cate_col))
def recode_not_at_junction(df):
    """Correction for Junction control col filled unknown for 0 where is should be 0 which is not a junction as
    as -1 in junction control more or less encoded means not a junction"""
    return df.select([F.when((F.col(c)==UNKNOWN_LABEL)&(F.col("junction_detail")=='0'),'0').otherwise(F.col(c)).alias(c) if c in  NOT_AT_JUNCTION_COLS else F.col(c) for c in df.columns])
def add_date_time_features(df, date_col = 'date',date_format = 'dd/MM/yyyy',time_col = 'time',time_format = 'HH:mm'):
    return  (df.withColumn(date_col , F.to_date(date_col,format=date_format) if date_format else F.to_date(date_col))
            .withColumn(time_col,F.to_timestamp(time_col,format=time_format) if time_format else F.to_timestamp(time_col))
            .withColumn("month", F.month(F.col(date_col)))
            .withColumn("hour", F.hour(F.col(time_col)))
            .drop(date_col)
            .drop(time_col))
def clean(df):
    return (df.transform(drop_unused_columns)
            .transform(convert_missing_codes)
            .transform(fill_categorical_nulls)
            .transform(recode_not_at_junction)
            .transform(add_date_time_features))
def assert_clean(df):
    checks = {}   
    # Check family 1: nulls where none are allowed
    must_have_values = ["collision_index", "collision_severity", "month", "hour"] + cate_col
    for c in must_have_values:
        checks[f"nulls in {c}"] = F.count(F.when(F.col(c).isNull(), 1))
    # Check family 2: a range check
    checks["month outside 1-12"] = F.count(F.when(~F.col("month").between(1, 12), 1))
    checks["collision severity in [1,2,3]"] = F.count(F.when(~F.col("collision_severity").isin(1,2,3),1))
    for c in cate_col:
        checks[f"leftover code (-1 or 99) in {c}"] = F.count(F.when(F.col(c).isin("-1","99"),1))
    # in below we accept the null tp come from convert missing code in speed limit
    checks["Speed limit is not null and in range [20,30,40,50,60,70]"] = F.count(F.when((F.col("speed_limit").isNotNull()) &(~F.col("speed_limit").isin(20,30,40,50,60,70)),1))

    ## check family 3: hours in range check
    checks["hours outside 0-23"] = F.count(F.when(~F.col("hour").between(0,23),1))

    checks["junction_control Unknown where junction_detail is 0"] = F.count(
    F.when((F.col("junction_detail") == "0") & (F.col("junction_control") == UNKNOWN_LABEL), 1))

    # Run ALL checks in a single Spark job, then bring the one result row back
    result = df.select(*[expr.alias(name) for name, expr in checks.items()],
                       F.count("*").alias("n_rows"),
                       F.countDistinct("collision_index").alias("n_distinct_ids"),
                       ).first().asDict()
    n_rows = result.pop("n_rows")
    n_distinct_ids = result.pop("n_distinct_ids")

    # Keep only the checks that found bad rows
    problems = [f"{name}: {n} rows" for name, n in result.items() if n > 0]
    if n_rows != n_distinct_ids:
        problems.append(f"duplicate ids: {n_rows - n_distinct_ids} extra rows")
    for c in ("date", "time"):
        if c in df.columns:
            problems.append(f"column '{c}' should have been dropped")

    if problems:
        raise AssertionError("clean() output failed checks:\n" + "\n".join(problems))
    print(f"clean() checks passed: {n_rows} rows, {len(df.columns)} columns")
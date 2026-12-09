"""PySpark feature preprocessing pipeline for numeric and categorical columns.

Casts numeric feature columns to double precision, imputes missing numeric
values using the median, scales assembled numeric features to zero mean and
unit variance, indexes and one-hot encodes categorical columns, combines
scaled numeric and one-hot encoded features into a single feature vector, and
selects modeling output columns.

Functions:
    to_double: Cast configured numeric columns to double while preserving all
        other DataFrame columns.
    make_imputer: Create a median Imputer stage for numeric columns.
    imp_vector_assembler: Assemble imputed numeric columns into a single
        feature vector before scaling.
    imp_standard_scaler: Standardize assembled numeric features using mean and
        standard deviation.
    make_stringindexer: Convert categorical columns into numeric index columns,
        keeping unseen or invalid categories.
    make_onehotencoder: One-hot encode indexed categorical columns into binary
        indicator vectors.
    make_vector_assembler: Combine scaled numeric features and one-hot
        encoded categorical features into the final feature vector.
    build_pipeline: Assemble all preprocessing stages into a PySpark ML
        Pipeline.
    select_model_cols: Select the ID column, label column, and final
        feature vector column from a transformed DataFrame.

Constants:
    CAT_COLS: Categorical feature column names including month and hour.
    NUM_COLS: Numeric feature column names to cast, impute, and scale.
    IMP_COLS: Output column names for imputed numeric features.
    IDX_COLS: Output column names for string-indexed categorical features.
    OH_COLS: Output column names for one-hot encoded categorical features.
    IMP_RAW: Intermediate vector column name for unscaled imputed features.
    IMP_FEATURE: Output vector column name for standardized numeric features.
    FEATURE_COLS: Final assembled feature vector column name.
"""
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer,StringIndexer,OneHotEncoder,VectorAssembler ,StandardScaler
from pyspark.sql import functions as F
from src.cleaning import cate_col

CAT_COLS = cate_col + ["month","hour"]
NUM_COLS = ['speed_limit']
IMP_COLS = [c + "_imp" for c in NUM_COLS]
IDX_COLS = [c + "_idx" for c in CAT_COLS]
OH_COLS = [c + "_oh" for c in CAT_COLS]
IMP_RAW= "raw_imp_feature"
IMP_FEATURE = "imp_features"
FEATURE_COLS= "final_features"
def to_double(df):
    return df.select([
        F.col(c).cast("double").alias(c) if c in NUM_COLS else F.col(c)
        for c in df.columns
    ])
def make_imputer():
    return Imputer(inputCols=NUM_COLS, outputCols=IMP_COLS, strategy="median")
def imp_vector_assembler():
    return VectorAssembler(inputCols=IMP_COLS,outputCol= IMP_RAW,handleInvalid="error")
def imp_standard_scaler():
    return StandardScaler(inputCol=IMP_RAW,outputCol=IMP_FEATURE,withMean=True,withStd=True)
def make_stringindexer():
    return StringIndexer(inputCols=CAT_COLS,outputCols=IDX_COLS,handleInvalid="keep")
def make_onehotencoder():
    return OneHotEncoder(inputCols=IDX_COLS,outputCols=OH_COLS,handleInvalid="keep")
def make_vector_assembler():
    return VectorAssembler(inputCols=[IMP_FEATURE]+OH_COLS,outputCol=FEATURE_COLS,handleInvalid="error")
def build_pipeline():
    return Pipeline(stages=[make_imputer(),imp_vector_assembler(),imp_standard_scaler(),make_stringindexer(),make_onehotencoder(),make_vector_assembler()])
def select_model_cols(df,id_col ='collision_index',label_col = 'serious_or_fatal'):
    return df.select([id_col,label_col,FEATURE_COLS])
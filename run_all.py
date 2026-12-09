import json
import os
import sys

import numpy as np
import pandas as pd

# On Windows, Spark must be told which Python to start for its workers.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession, functions as F
from src.cleaning import clean,cate_col,assert_clean
from src.split import  load_id_frame, make_split , check_split ,save_split,SEED,TEST_SHARE,RATE_TOL
from src.preprocessing import build_pipeline , select_model_cols,to_double
from src.labels import add_label


BOOTSTRAP = 1000 ### to be edited if used else delete it.


HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
CFG = json.load(open("project.json", encoding="utf-8"))
METRIC = CFG["primary_metric"]
TARGET = CFG["target"]
DATA = CFG["dataset"]["file"]
ID_COL = CFG["id_column"]
##os.makedirs("results", exist_ok=True)
# ---------------------------------------------------------------- Spark
spark = (SparkSession.builder.master("local[*]").appName("ttds-project")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
raw  = spark.read.csv(DATA, header=True, inferSchema=True)
cleaned = clean(raw)
assert_clean(cleaned)
labelled = add_label(cleaned)
prepared = to_double(labelled)
pdf = load_id_frame(prepared,label_col=TARGET,id_col=ID_COL)
train_df,test_df = make_split(pdf,label_col=TARGET,test_share=TEST_SHARE,seed=SEED)
check_split(full_df=pdf,train_df=train_df,test_df=test_df,label_col=TARGET,id_col=ID_COL,rate_tol=RATE_TOL)
save_split(train_df=train_df,test_df=test_df,id_col=ID_COL)

train_ids = spark.read.csv("results/train_ids.csv", header=True)
test_ids = spark.read.csv("results/test_ids.csv", header=True)

train = prepared.join(train_ids , on=ID_COL,how='left_semi')
test = prepared.join(test_ids,on=ID_COL,how='left_semi')

pipeline = build_pipeline()
fitted_pipeline = pipeline.fit(train)
train_p = fitted_pipeline.transform(train)
test_p = fitted_pipeline.transform(test)


with open("results/spark_plan.txt", "w", encoding="utf-8") as fh:
    fh.write(test_p._jdf.queryExecution().toString())
only_features_train_df = select_model_cols(train_p)
only_features_test_df = select_model_cols(test_p)
only_features_test_df.printSchema()
only_features_train_df.columns
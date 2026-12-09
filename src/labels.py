# src/labels.py
from pyspark.sql import functions as F

SEVERE_CODES = (1, 2)   # 1 = Fatal, 2 = Serious

def add_label(df):
    """Binary target: 1 if Fatal or Serious, else 0."""
    return df.withColumn("serious_or_fatal", F.col("collision_severity").isin(*SEVERE_CODES).cast("int"))
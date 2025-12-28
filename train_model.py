from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, unix_timestamp, trim, lower
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler
)
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
import os
import pandas as pd

# --------------------------------------------------
# Spark Session
# --------------------------------------------------
spark = (
    SparkSession.builder
    .appName("AdultIncomeTraining")
    .master("local[*]")
    .getOrCreate()
)

# --------------------------------------------------
# Load dataset (CORRECT PATH)
# --------------------------------------------------
data_path = "file:///D:/spark-batch-scoring/data/adult_with_timestamp.csv"

df = spark.read.csv(
    data_path,
    header=True,
    inferSchema=True
)

# --------------------------------------------------
# Normalize column names
# --------------------------------------------------
for c in df.columns:
    df = df.withColumnRenamed(c, c.strip().lower().replace("-", "_"))

print("\nColumns after normalization:")
print(df.columns)

# --------------------------------------------------
# Label preparation
# --------------------------------------------------
# Adult dataset keeps a leading space in income; trim/lower so labels are detected.
df = df.withColumn(
    "label",
    when(lower(trim(col("income"))) == ">50k", 1).otherwise(0)
)

# --------------------------------------------------
# Timestamp handling (convert to numeric)
# --------------------------------------------------
df = df.withColumn(
    "timestamp_epoch",
    unix_timestamp(col("timestamp"))
)

# --------------------------------------------------
# Feature columns
# --------------------------------------------------
categorical_cols = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country"
]

numeric_cols = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "timestamp_epoch"
]

print("\nCategorical columns:", categorical_cols)
print("Numerical columns:", numeric_cols)

# --------------------------------------------------
# Index + Encode categorical features
# --------------------------------------------------
indexers = [
    StringIndexer(
        inputCol=c,
        outputCol=f"{c}_idx",
        handleInvalid="skip"
    )
    for c in categorical_cols
]

encoders = [
    OneHotEncoder(
        inputCol=f"{c}_idx",
        outputCol=f"{c}_ohe"
    )
    for c in categorical_cols
]

# --------------------------------------------------
# Assemble features
# --------------------------------------------------
assembler = VectorAssembler(
    inputCols=[f"{c}_ohe" for c in categorical_cols] + numeric_cols,
    outputCol="features"
)

# --------------------------------------------------
# Model
# --------------------------------------------------
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=20
)

# --------------------------------------------------
# Pipeline
# --------------------------------------------------
pipeline = Pipeline(
    stages=indexers + encoders + [assembler, lr]
)

# --------------------------------------------------
# Train / Test split (STRATIFIED SAFETY)
# --------------------------------------------------
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

label_counts = train_df.groupBy("label").count().collect()

if len(label_counts) < 2:
    print("\nWARNING: Only one class present in training data.")
    print("Switching to accuracy metric instead of AUC.")
    evaluate_auc = False
else:
    evaluate_auc = True

# --------------------------------------------------
# Train model
# --------------------------------------------------
model = pipeline.fit(train_df)
preds = model.transform(test_df)

# --------------------------------------------------
# Evaluation
# --------------------------------------------------
if evaluate_auc:
    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )
    auc = evaluator.evaluate(preds)
    print("\nAUC:", auc)
else:
    accuracy = (
        preds
        .withColumn("correct", (col("prediction") == col("label")).cast("int"))
        .agg({"correct": "avg"})
        .collect()[0][0]
    )
    print("\nAccuracy:", accuracy)

# --------------------------------------------------
# WINDOWS-SAFE OUTPUT (NO HADOOP WRITES)
# --------------------------------------------------
os.makedirs("output", exist_ok=True)

pdf = (
    preds
    .select("label", "prediction", "probability")
    .limit(2000)
    .toPandas()
)

pdf.to_csv("output/sample_predictions.csv", index=False)

print("\nTraining completed successfully.")
print("Predictions saved to output/sample_predictions.csv")

spark.stop()

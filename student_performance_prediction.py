"""
Student Performance Prediction using Apache Spark MLlib
Run: spark-submit student_performance_prediction.py
Input: student_dataset.csv (same folder)
"""
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import (LinearRegression, DecisionTreeRegressor,
                                   RandomForestRegressor, GBTRegressor)
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline

spark = SparkSession.builder \
    .appName("Student Performance Prediction") \
    .master("local[*]") \
    .getOrCreate()

# 1. Load dataset into a Spark DataFrame
df = spark.read.csv("student_dataset.csv", header=True, inferSchema=True)
df.printSchema()
df.show(5)
df = df.dropna()

feature_cols = ["attendance_percentage", "study_hours_per_day",
                "previous_score", "assignment_score", "sleep_hours",
                "internet_access", "extracurricular_hours"]

# 2. Combine features into one vector column (required by MLlib)
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

# 3. Split into training (80%) and testing (20%) data
train_data, test_data = df.randomSplit([0.8, 0.2], seed=42)

models = {
    "Linear Regression": LinearRegression(featuresCol="features",
                                          labelCol="final_score"),
    "Decision Tree": DecisionTreeRegressor(featuresCol="features",
                                           labelCol="final_score"),
    "Random Forest": RandomForestRegressor(featuresCol="features",
                                           labelCol="final_score",
                                           numTrees=100, seed=42),
    "Gradient Boosted Trees": GBTRegressor(featuresCol="features",
                                           labelCol="final_score",
                                           maxIter=50, seed=42),
}

evaluators = {
    "RMSE": RegressionEvaluator(labelCol="final_score",
                                predictionCol="prediction", metricName="rmse"),
    "MAE": RegressionEvaluator(labelCol="final_score",
                               predictionCol="prediction", metricName="mae"),
    "R2": RegressionEvaluator(labelCol="final_score",
                              predictionCol="prediction", metricName="r2"),
}

# 4. Train, predict and evaluate every model
for name, model in models.items():
    pipeline = Pipeline(stages=[assembler, model])
    fitted = pipeline.fit(train_data)
    predictions = fitted.transform(test_data)
    print(f"\n{name}")
    for metric, evaluator in evaluators.items():
        print(f"  {metric}: {evaluator.evaluate(predictions):.4f}")
    predictions.select("final_score", "prediction").show(5)

# 5. Predict for a new student using the Linear Regression model
new_student = spark.sql("""
    SELECT 85.0 AS attendance_percentage, 5.0 AS study_hours_per_day,
           72.0 AS previous_score, 80.0 AS assignment_score,
           7.0 AS sleep_hours, 1 AS internet_access,
           1 AS extracurricular_hours
""")
best = Pipeline(stages=[assembler, models["Linear Regression"]]).fit(train_data)
print("\nPredicted final score for the new student:")
best.transform(new_student).select("prediction").show()

spark.stop()

# Student Performance Prediction using Apache Spark MLlib

Activity Report — Big Data Analytics (22CS71),
Sharnbasva University, Kalaburagi. VII Semester, Academic Year 2026–2027.

## Team
- Sharan Prakash M Y – SG23CSE129
- Vishwanath Reddy – SG23CSE178
- Sharan Gouda – SG24CSE505

Under the guidance of Dr. Veerendra, Project Guide.

## About
This activity predicts student final scores using Apache Spark MLlib.
Features such as attendance percentage, study hours, previous score,
assignment score, sleep hours, internet access and extracurricular hours
are used to train and compare regression models: Linear Regression,
Decision Tree, Random Forest and Gradient Boosted Trees.
Linear Regression performed best with RMSE 5.8546, MAE 4.6883 and R² 0.6997.

## Files
- `student_performance_prediction.py` — PySpark MLlib implementation
- `student_dataset.csv` — dataset (1,200 records)
- `output.txt` — Spark run output
- `Activity-Report.pdf` — activity report

## Requirements
- Python 3
- Apache Spark / PySpark

```bash
pip install pyspark
python student_performance_prediction.py
```

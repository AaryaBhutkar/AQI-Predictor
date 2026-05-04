# Data Folder

Place the Air Quality Data in India file `city_day.csv` in this folder.

Expected path used by the training script:

```text
data/city_day.csv
```

The final safe model predicts `AQI_Bucket`. Numeric `AQI` may be used only for label handling or leakage auditing and must not be included in the model feature matrix.

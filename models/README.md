# Models Folder

The final trained model is saved here after running:

```bash
python -m src.train --data-path data/city_day.csv
```

Expected output:

```text
models/final_aqi_model.joblib
```

Model binaries are ignored by `.gitignore` because they can be regenerated and may become large. Keep this README so the folder remains documented in GitHub.

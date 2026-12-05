# NYC Taxi Fare API

A small Flask API that predicts the fare of a New York City yellow-cab ride from the pickup time,
pickup and dropoff coordinates and passenger count. The model is an XGBoost regressor trained on the
Kaggle *New York City Taxi Fare Prediction* data (rides from 2009 to June 2015).

**Live demo:** `https://<your-service>.onrender.com` (free tier: the first request after a quiet
period can take a minute while the service wakes up)

The full analysis, cleaning, feature engineering and model comparison are in the notebook:
`<link to your notebook>`.

## Try it

```bash
curl -X POST https://<your-service>.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"pickup_datetime": "2015-01-27 13:08:24",
       "pickup_longitude": -73.97332, "pickup_latitude": 40.763805,
       "dropoff_longitude": -73.98143, "dropoff_latitude": 40.743835,
       "passenger_count": 1}'
```

Response: `{"predicted_fare": <dollars>}`. Send a JSON list of rides (up to 1000) to get
`{"predictions": [...]}`. If a pickup time falls outside 2009-2015 the response also carries a `warnings` list.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness, whether the model loaded, and the model's validation metric |
| GET | `/schema` | The fields `/predict` expects, valid ranges and an example |
| POST | `/predict` | Fare for one ride (JSON object) or many rides (JSON list) |

Required fields: `pickup_datetime` (string), `pickup_longitude`, `pickup_latitude`,
`dropoff_longitude`, `dropoff_latitude`, `passenger_count` (whole number, 1 to 6).
Coordinates must fall inside the area the model was trained on (roughly the New York City region);
anything else returns a 400 with an explanation.

## The model

- **Algorithm:** XGBRegressor (500 trees, `max_depth=8`, `learning_rate=0.1`, `colsample_bytree=0.8`)
- **Data:** a 1.84% random sample of the 55-million-row training file (about 993,000 rides after cleaning)
- **Validation RMSE:** 3.5422 dollars on a 20% hold-out. For comparison: always predicting the average
  fare gives 9.6105, linear regression 4.5536, a tuned random forest 3.5898
- **Final model:** refit on all of the cleaned sample (train + validation), so the validation figure
  describes the model trained on 80% of it
- **Features:** straight-line (haversine) distance, pickup time parts (year, month, day, weekday, hour),
  airport flags and distances for JFK, EWR and LaGuardia, distances to Times Square, the Met and the WTC,
  a street-grid distance estimate, and weekend / night / rush-hour flags

## Deploy on Render

1. Push this repository to GitHub (include `artifacts/`).
2. In Render: **New** then **Web Service**, connect the repository, choose **Docker** as the language.
3. Pick the **Free** instance type and set the **Health Check Path** to `/health`.

## Limitations

- Trained on rides from January 2009 to June 2015. Later dates are extrapolation and ignore later fare changes.
- It uses straight-line distance, with no route, traffic or weather information.
- Fares in the data include tolls and noisy entries, which puts a floor under the achievable error.
- During training, about 9,800 rides with a missing GPS distance had their distance estimated from the
  fare. The API cannot do that (the fare is what it predicts), so it always uses the real straight-line distance.
- The pickup time is used as the clock time given, with no time-zone conversion, the same as in training.
- No authentication or rate limiting, so this is a demo service.

"""
features.py - request validation and feature engineering for the NYC taxi fare model.

Mirrors the training notebook (cells that build H_Distance, the time features and the
airport / landmark / tariff features). Needs only numpy and pandas, so it can be tested
without the model.
"""
import numpy as np
import pandas as pd

# Same bounding box the notebook used to clean the training data (taken from the test set)
BOUNDARY = {
    "min_longitude": -74.263245,
    "min_latitude": 40.568974,
    "max_longitude": -72.986534,
    "max_latitude": 41.709557,
}

COORD_COLS = ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]
REQUIRED = ["pickup_datetime"] + COORD_COLS + ["passenger_count"]
TRAIN_YEARS = (2009, 2015)  # the training data runs from 2009-01 to 2015-06

NYC_AIRPORTS = {
    "JFK": {"min_lng": -73.8352, "min_lat": 40.6195, "max_lng": -73.7401, "max_lat": 40.6659},
    "EWR": {"min_lng": -74.1925, "min_lat": 40.6700, "max_lng": -74.1531, "max_lat": 40.7081},
    "LaGuardia": {"min_lng": -73.8895, "min_lat": 40.7664, "max_lng": -73.8550, "max_lat": 40.7931},
}

NYC_LANDMARKS = {
    "JFK": (40.6413, -73.7781),
    "EWR": (40.6895, -74.1745),
    "LGA": (40.7769, -73.8740),
    "TimesSquare": (40.7580, -73.9855),
    "MetMuseum": (40.7794, -73.9632),
    "WTC": (40.7127, -74.0134),
}


def haversine_np(lat1, lng1, lat2, lng2):
    """Great-circle distance in km (same function as the notebook)."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlng = np.radians(lng2 - lng1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlng / 2.0) ** 2
    return (2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))).astype("float32")


def parse_records(records):
    """Validate the request records. Raises ValueError with a readable message."""
    if not records:
        raise ValueError("Empty request.")
    if not all(isinstance(r, dict) for r in records):
        raise ValueError("Each record must be a JSON object.")

    df = pd.DataFrame.from_records(records)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    df = df[REQUIRED].copy()
    if df.isnull().any().any():
        raise ValueError("Required fields must not be null.")

    if not df["pickup_datetime"].map(lambda v: isinstance(v, str)).all():
        raise ValueError("pickup_datetime must be a string such as '2015-01-27 13:08:24'.")
    for c in COORD_COLS + ["passenger_count"]:
        df[c] = pd.to_numeric(df[c], errors="raise")
    if not np.isfinite(df[COORD_COLS + ["passenger_count"]].to_numpy(dtype="float64")).all():
        raise ValueError("Coordinates and passenger_count must be finite numbers.")

    pc = df["passenger_count"]
    if ((pc % 1) != 0).any() or (pc < 1).any() or (pc > 6).any():
        raise ValueError("passenger_count must be a whole number from 1 to 6.")

    in_bounds = (
        df["pickup_longitude"].between(BOUNDARY["min_longitude"], BOUNDARY["max_longitude"])
        & df["pickup_latitude"].between(BOUNDARY["min_latitude"], BOUNDARY["max_latitude"])
        & df["dropoff_longitude"].between(BOUNDARY["min_longitude"], BOUNDARY["max_longitude"])
        & df["dropoff_latitude"].between(BOUNDARY["min_latitude"], BOUNDARY["max_latitude"])
    )
    if not in_bounds.all():
        bad = [int(i) for i in np.flatnonzero(~in_bounds.to_numpy())][:5]
        raise ValueError(
            "Coordinates outside the area the model was trained on "
            f"(longitude {BOUNDARY['min_longitude']} to {BOUNDARY['max_longitude']}, "
            f"latitude {BOUNDARY['min_latitude']} to {BOUNDARY['max_latitude']}). "
            f"Check record(s) {bad}."
        )

    ts = pd.to_datetime(df["pickup_datetime"], errors="raise")
    if ts.dt.tz is not None:
        # The training data uses the raw clock time, so keep the wall-clock time as given
        ts = ts.dt.tz_localize(None)
    return df, ts


def build_features(records, input_cols, input_dtypes):
    """Return (X, warnings): the model input frame, in training column order and dtypes."""
    df, ts = parse_records(records)
    warnings = []
    if ((ts.dt.year < TRAIN_YEARS[0]) | (ts.dt.year > TRAIN_YEARS[1])).any():
        warnings.append(
            f"pickup_datetime is outside the {TRAIN_YEARS[0]}-{TRAIN_YEARS[1]} training range; "
            "the prediction extrapolates and does not reflect later fare changes."
        )

    out = pd.DataFrame(index=df.index)
    for c in COORD_COLS:
        out[c] = df[c].astype("float32")
    out["passenger_count"] = df["passenger_count"].astype("uint8")

    out["H_Distance"] = haversine_np(
        out["pickup_latitude"], out["pickup_longitude"],
        out["dropoff_latitude"], out["dropoff_longitude"],
    )

    out["Year"] = ts.dt.year
    out["Month"] = ts.dt.month
    out["Date"] = ts.dt.day
    out["Day_of_Week"] = ts.dt.dayofweek   # Monday = 0 ... Sunday = 6
    out["Hour"] = ts.dt.hour

    for code, box in NYC_AIRPORTS.items():
        out[f"is_pickup_{code}"] = (
            (out["pickup_latitude"] >= box["min_lat"]) & (out["pickup_latitude"] <= box["max_lat"])
            & (out["pickup_longitude"] >= box["min_lng"]) & (out["pickup_longitude"] <= box["max_lng"])
        ).astype("uint8")
        out[f"is_dropoff_{code}"] = (
            (out["dropoff_latitude"] >= box["min_lat"]) & (out["dropoff_latitude"] <= box["max_lat"])
            & (out["dropoff_longitude"] >= box["min_lng"]) & (out["dropoff_longitude"] <= box["max_lng"])
        ).astype("uint8")

    for name, (lat, lng) in NYC_LANDMARKS.items():
        out[f"pickup_dist_{name}"] = haversine_np(out["pickup_latitude"], out["pickup_longitude"], lat, lng)
        out[f"dropoff_dist_{name}"] = haversine_np(out["dropoff_latitude"], out["dropoff_longitude"], lat, lng)

    out["abs_diff_longitude"] = (out["dropoff_longitude"] - out["pickup_longitude"]).abs()
    out["abs_diff_latitude"] = (out["dropoff_latitude"] - out["pickup_latitude"]).abs()
    out["manhattan_dist"] = (out["abs_diff_latitude"] * 111.0) + (out["abs_diff_longitude"] * 85.0)

    out["is_weekend"] = out["Day_of_Week"].isin([5, 6]).astype("uint8")
    out["is_night"] = ((out["Hour"] >= 20) | (out["Hour"] < 6)).astype("uint8")
    out["is_rush_hour"] = ((out["Day_of_Week"] < 5) & (out["Hour"] >= 16) & (out["Hour"] < 20)).astype("uint8")

    absent = [c for c in input_cols if c not in out.columns]
    if absent:
        raise RuntimeError(f"Model expects features that features.py does not build: {absent}")
    return out[input_cols].astype(input_dtypes), warnings

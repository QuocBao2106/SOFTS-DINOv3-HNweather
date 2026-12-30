from __future__ import annotations

import email.utils
import json
import math
import os
import random
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_DIR_ENV = os.getenv("MODEL_DIR")
MODEL_DIR = (
    Path(MODEL_DIR_ENV)
    if MODEL_DIR_ENV and Path(MODEL_DIR_ENV).is_absolute()
    else BASE_DIR / (MODEL_DIR_ENV or "checkpoints/HanoiWeather_SOFTS_FINAL_168_24")
)
WEIGHTS_PATH = MODEL_DIR / "checkpoint.pth"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
CONFIG_PATH = MODEL_DIR / "config.json"

VISUAL_CROSSING_BASE_URL = (
    "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/"
)
WEATHER_PROVIDER_NAME = "Visual Crossing Weather API"
LATITUDE = float(os.getenv("WEATHER_LATITUDE", "21.0278"))
LONGITUDE = float(os.getenv("WEATHER_LONGITUDE", "105.8342"))
TIMEZONE = "Asia/Ho_Chi_Minh"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WEATHER_API_MIN_INTERVAL_SECONDS = float(os.getenv("WEATHER_API_MIN_INTERVAL_SECONDS", "0.35"))
WEATHER_API_CONCURRENCY_MAX_RETRIES = int(os.getenv("WEATHER_API_CONCURRENCY_MAX_RETRIES", "2"))
WEATHER_API_BACKOFF_BASE_SECONDS = float(os.getenv("WEATHER_API_BACKOFF_BASE_SECONDS", "0.8"))
WEATHER_API_BACKOFF_MAX_SECONDS = float(os.getenv("WEATHER_API_BACKOFF_MAX_SECONDS", "4.0"))
WEATHER_API_QUOTA_DEFAULT_COOLDOWN_SECONDS = float(
    os.getenv("WEATHER_API_QUOTA_DEFAULT_COOLDOWN_SECONDS", "60.0")
)
WEATHER_API_UNKNOWN_429_COOLDOWN_SECONDS = float(
    os.getenv("WEATHER_API_UNKNOWN_429_COOLDOWN_SECONDS", "30.0")
)
WEATHER_API_CONCURRENCY_EXHAUSTED_COOLDOWN_SECONDS = float(
    os.getenv("WEATHER_API_CONCURRENCY_EXHAUSTED_COOLDOWN_SECONDS", "15.0")
)
WEATHER_API_CONCURRENCY_EXHAUSTED_COOLDOWN_MAX_SECONDS = 30.0
WEATHER_API_MAX_INLINE_RETRY_AFTER_SECONDS = float(
    os.getenv("WEATHER_API_MAX_INLINE_RETRY_AFTER_SECONDS", "5.0")
)
CURRENT_CACHE_TTL_SECONDS = int(os.getenv("CURRENT_CACHE_TTL_SECONDS", "1800"))
DAILY_CACHE_TTL_SECONDS = int(os.getenv("DAILY_CACHE_TTL_SECONDS", "7200"))
AI_FORECAST_CACHE_TTL_SECONDS = int(os.getenv("AI_FORECAST_CACHE_TTL_SECONDS", "28800"))
MAX_STALE_SECONDS = int(os.getenv("MAX_STALE_SECONDS", "86400"))

DEFAULT_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover",
]
VISUAL_CROSSING_FEATURE_MAP = {
    "temperature_2m": "temp",
    "relative_humidity_2m": "humidity",
    "precipitation": "precip",
    "wind_speed_10m": "windspeed",
    "cloud_cover": "cloudcover",
}
FEATURE_LABELS = {
    "temperature_2m": {"label": "Nhiệt độ", "unit": "°C"},
    "relative_humidity_2m": {"label": "Độ ẩm", "unit": "%"},
    "precipitation": {"label": "Lượng mưa", "unit": "mm"},
    "wind_speed_10m": {"label": "Tốc độ gió", "unit": "km/h"},
    "cloud_cover": {"label": "Độ che phủ mây", "unit": "%"},
}

app = FastAPI(
    title="HanoiWeather AI API",
    version="1.0.0",
    description="SOFTS hourly weather forecasting API for Hanoi.",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_model = None
_scaler = None
_config: dict[str, Any] = {}
_model_error: str | None = None
_model_lock = threading.Lock()
_cache: dict[str, tuple[float, float, Any]] = {}
_cache_lock = threading.Lock()
_key_locks: dict[str, threading.Lock] = {}
_weather_api_lock = threading.Lock()
_weather_api_state_lock = threading.Lock()
_weather_api_session = requests.Session()
_last_weather_api_request_at = 0.0
_weather_api_cooldown_until = 0.0
_weather_api_cooldown_detail: dict[str, Any] = {}


def _get_key_lock(key: str) -> threading.Lock:
    with _cache_lock:
        lock = _key_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _key_locks[key] = lock
        return lock


def _error_reason_text(detail: Any) -> str:
    if isinstance(detail, dict):
        return str(detail.get("message") or detail.get("code") or detail)
    return str(detail)


def _cached(
    key: str,
    ttl_seconds: int,
    producer,
    max_stale_seconds: int | None = None,
):
    now = time.time()
    with _cache_lock:
        item = _cache.get(key)
        if item and item[0] > now:
            return item[2]

    key_lock = _get_key_lock(key)
    with key_lock:
        now = time.time()
        with _cache_lock:
            item = _cache.get(key)
            if item and item[0] > now:
                return item[2]

        try:
            value = producer()
        except HTTPException as exc:
            if exc.status_code in (429, 502, 504):
                with _cache_lock:
                    stale_item = _cache.get(key)
                stale_limit = MAX_STALE_SECONDS if max_stale_seconds is None else max_stale_seconds
                check_now = time.time()
                if (
                    stale_item is not None
                    and (check_now - stale_item[1]) <= stale_limit
                    and isinstance(stale_item[2], dict)
                ):
                    fallback = dict(stale_item[2])
                    fallback["stale"] = True
                    fallback["stale_reason"] = _error_reason_text(exc.detail)
                    fallback["cached_at"] = datetime.fromtimestamp(
                        stale_item[1], ZoneInfo(TIMEZONE)
                    ).isoformat(timespec="seconds")
                    return fallback
            raise

        fetched_at = time.time()
        with _cache_lock:
            _cache[key] = (fetched_at + ttl_seconds, fetched_at, value)
        return value


def _load_model() -> None:
    """Load the exported SOFTS checkpoint once. The website still serves live provider data if absent."""
    global _model, _scaler, _config, _model_error

    missing = [str(path) for path in (WEIGHTS_PATH, SCALER_PATH, CONFIG_PATH) if not path.exists()]
    if missing:
        _model_error = "Thiếu tệp mô hình: " + ", ".join(Path(p).name for p in missing)
        return

    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            config = json.load(f)

        features = config.get("features", DEFAULT_FEATURES)
        if features != DEFAULT_FEATURES:
            raise ValueError(
                "Danh sách features trong config.json không khớp với API. "
                f"Nhận được: {features}"
            )

        # Use the same architecture settings as the final SOFTS experiment.
        args = SimpleNamespace(
            model="SOFTS",
            seq_len=int(config.get("seq_len", 168)),
            pred_len=int(config.get("pred_len", 24)),
            features="M",
            freq=config.get("freq", "h"),
            d_model=int(config.get("d_model", 128)),
            d_core=int(config.get("d_core", 64)),
            d_ff=int(config.get("d_ff", 128)),
            e_layers=int(config.get("e_layers", 2)),
            dropout=float(config.get("dropout", 0.0)),
            activation=config.get("activation", "gelu"),
            use_norm=bool(config.get("use_norm", True)),
        )

        from models import SOFTS
        model = SOFTS.Model(args).float().to(DEVICE)
        state = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        model.eval()

        scaler = joblib.load(SCALER_PATH)
        if getattr(scaler, "n_features_in_", len(features)) != len(features):
            raise ValueError("scaler.pkl không có đúng 5 biến đầu vào.")

        _model = model
        _scaler = scaler
        _config = config
        _model_error = None
    except Exception as exc:  # report diagnostics through /api/status
        _model = None
        _scaler = None
        _config = {}
        _model_error = f"Không thể tải mô hình: {type(exc).__name__}: {exc}"


@app.on_event("startup")
def startup_event() -> None:
    _load_model()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "HanoiWeather AI",
        "model_loaded": _model is not None,
        "model_name": "SOFTS",
        "device": str(DEVICE),
        "model_error": _model_error,
    }


@app.get("/api/status")
def status():
    return {
        "model_loaded": _model is not None,
        "model_name": "SOFTS",
        "model_artifacts": {
            "checkpoint": WEIGHTS_PATH.exists(),
            "scaler": SCALER_PATH.exists(),
            "config": CONFIG_PATH.exists(),
        },
        "model_error": _model_error,
        "training_data_end": _config.get("data_end", "2025-12-31"),
        "device": str(DEVICE),
        "weather_source": WEATHER_PROVIDER_NAME,
        "timezone": TIMEZONE,
    }


def _get_visual_crossing_api_key() -> str:
    api_key = os.getenv("VISUAL_CROSSING_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail=(
                "Thiếu cấu hình biến môi trường VISUAL_CROSSING_API_KEY "
                f"cho {WEATHER_PROVIDER_NAME}."
            ),
        )
    return api_key


def _sanitize_secret(text: str, api_key: str | None = None) -> str:
    result = str(text or "")
    if api_key:
        result = result.replace(api_key, "[REDACTED]")
    result = re.sub(r"([?&]key=)[^&\s'\"]+", r"\1[REDACTED]", result, flags=re.IGNORECASE)
    return result


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _extract_ratelimit_headers(headers: Any) -> dict[str, str]:
    extracted: dict[str, str] = {}
    if not headers:
        return extracted
    for name, val in headers.items():
        low = str(name).lower()
        if low.startswith("x-ratelimit-") or low == "retry-after":
            extracted[low] = str(val)
    return extracted


def _parse_ratelimit_reset_seconds(ratelimit_headers: dict[str, str]) -> float | None:
    reset_after = ratelimit_headers.get("x-ratelimit-reset-after")
    if reset_after is not None:
        try:
            return max(0.0, float(reset_after))
        except ValueError:
            pass
    reset_val = ratelimit_headers.get("x-ratelimit-reset")
    if reset_val is not None:
        try:
            num = float(reset_val)
            if num > 1_000_000_000:
                return max(0.0, num - time.time())
            return max(0.0, num)
        except ValueError:
            pass
    return None


def _classify_429(
    reason: str,
    retry_after: float | None,
    ratelimit_headers: dict[str, str],
) -> str:
    low = (reason or "").lower()
    concurrency_tokens = ("concurrent", "concurrency", "simultaneous", "burst", "in-flight")
    quota_tokens = (
        "daily",
        "hourly",
        "minutely",
        "monthly",
        "quota",
        "api request limit",
        "limit exceeded",
        "per minute",
        "per hour",
        "per day",
        "maximum number",
        "result records",
        "records",
        "cost",
        "account",
    )
    remaining_zero = any(
        k.startswith("x-ratelimit-remaining") and str(v).strip() == "0"
        for k, v in ratelimit_headers.items()
    )
    has_concurrency = any(tok in low for tok in concurrency_tokens)
    has_quota = any(tok in low for tok in quota_tokens)

    if has_quota or remaining_zero:
        return "quota"
    if has_concurrency:
        return "concurrency"
    return "unknown"


def _build_rate_limit_exception(
    kind: str,
    reason: str,
    retry_after: float | None,
    ratelimit_headers: dict[str, str],
) -> HTTPException:
    retry_after_int = int(math.ceil(retry_after)) if retry_after is not None else None
    if kind == "quota":
        base_msg = f"{WEATHER_PROVIDER_NAME} đang giới hạn quota (HTTP 429)."
    elif kind == "concurrency":
        base_msg = f"{WEATHER_PROVIDER_NAME} đang giới hạn request đồng thời (HTTP 429)."
    else:
        base_msg = f"{WEATHER_PROVIDER_NAME} đang giới hạn tần suất (HTTP 429)."

    clean_reason = _sanitize_secret(reason) if reason else ""
    if clean_reason and clean_reason not in base_msg:
        message = f"{base_msg} Lý do: {clean_reason}"
    else:
        message = base_msg
    if retry_after_int is not None and retry_after_int > 0:
        message = f"{message} Vui lòng thử lại sau khoảng {retry_after_int} giây."

    detail: dict[str, Any] = {
        "code": "weather_api_rate_limited",
        "kind": kind,
        "provider": WEATHER_PROVIDER_NAME,
        "message": message,
        "retry_after_seconds": retry_after_int,
        "rate_limit": ratelimit_headers,
    }
    headers = (
        {"Retry-After": str(retry_after_int)}
        if retry_after_int is not None and retry_after_int > 0
        else None
    )
    return HTTPException(status_code=429, detail=detail, headers=headers)


def _raise_if_provider_cooldown() -> None:
    with _weather_api_state_lock:
        now_mono = time.monotonic()
        if now_mono < _weather_api_cooldown_until:
            remaining = _weather_api_cooldown_until - now_mono
            cooldown_reason = _weather_api_cooldown_detail.get(
                "reason",
                "Đang trong thời gian cooldown do giới hạn tần suất.",
            )
            cooldown_headers = dict(_weather_api_cooldown_detail.get("rate_limit", {}))
            cooldown_kind = _weather_api_cooldown_detail.get("kind", "quota")
            raise _build_rate_limit_exception(
                cooldown_kind,
                cooldown_reason,
                remaining,
                cooldown_headers,
            )


def _extract_error_reason(response: Any, api_key: str) -> str:
    reason = ""
    try:
        err_payload = response.json()
        if isinstance(err_payload, dict):
            reason = str(err_payload.get("reason") or err_payload.get("message") or "")
    except (ValueError, AttributeError):
        reason = ""
    if not reason:
        raw_text = getattr(response, "text", "")
        if isinstance(raw_text, str) and raw_text.strip():
            reason = raw_text.strip()[:300]
    return _sanitize_secret(reason, api_key)


def _visual_crossing(path_suffix: str, params: dict[str, Any]) -> dict[str, Any]:
    global _last_weather_api_request_at, _weather_api_cooldown_until, _weather_api_cooldown_detail

    api_key = _get_visual_crossing_api_key()
    location = f"{LATITUDE},{LONGITUDE}"
    suffix = path_suffix.lstrip("/")
    url = f"{VISUAL_CROSSING_BASE_URL}{location}/{suffix}" if suffix else f"{VISUAL_CROSSING_BASE_URL}{location}"
    query_params = {
        "unitGroup": "metric",
        "timezone": TIMEZONE,
        "contentType": "json",
        "key": api_key,
        **params,
    }

    max_retries = max(0, WEATHER_API_CONCURRENCY_MAX_RETRIES)
    for attempt in range(max_retries + 1):
        _raise_if_provider_cooldown()

        # Serialize outbound weather API HTTP calls only; never sleep for backoff while holding this lock.
        with _weather_api_lock:
            _raise_if_provider_cooldown()
            with _weather_api_state_lock:
                gap = WEATHER_API_MIN_INTERVAL_SECONDS - (
                    time.monotonic() - _last_weather_api_request_at
                )
            if gap > 0:
                time.sleep(gap)
                _raise_if_provider_cooldown()
            try:
                response = _weather_api_session.get(url, params=query_params, timeout=20)
            except requests.RequestException as exc:
                safe_err = _sanitize_secret(str(exc), api_key)
                raise HTTPException(
                    status_code=502,
                    detail=f"Không lấy được dữ liệu từ {WEATHER_PROVIDER_NAME}: {safe_err}",
                ) from None
            finally:
                with _weather_api_state_lock:
                    _last_weather_api_request_at = time.monotonic()

        if response.status_code == 429:
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            ratelimit_headers = _extract_ratelimit_headers(response.headers)
            reason = _extract_error_reason(response, api_key)

            kind = _classify_429(reason, retry_after, ratelimit_headers)
            if kind != "concurrency":
                # Conservative handling for both "quota" and "unknown" 429: do not auto-retry.
                if retry_after is not None:
                    cooldown_wait = retry_after
                else:
                    reset_sec = _parse_ratelimit_reset_seconds(ratelimit_headers)
                    if reset_sec is not None:
                        cooldown_wait = reset_sec
                    elif kind == "quota":
                        cooldown_wait = WEATHER_API_QUOTA_DEFAULT_COOLDOWN_SECONDS
                    else:
                        cooldown_wait = WEATHER_API_UNKNOWN_429_COOLDOWN_SECONDS
                with _weather_api_state_lock:
                    _weather_api_cooldown_until = max(
                        _weather_api_cooldown_until, time.monotonic() + cooldown_wait
                    )
                    _weather_api_cooldown_detail = {
                        "kind": kind,
                        "reason": reason,
                        "rate_limit": ratelimit_headers,
                    }
                raise _build_rate_limit_exception(kind, reason, cooldown_wait, ratelimit_headers)

            # Concurrency 429 handling
            if retry_after is not None:
                if (
                    attempt < max_retries
                    and retry_after <= WEATHER_API_MAX_INLINE_RETRY_AFTER_SECONDS
                ):
                    time.sleep(retry_after)
                    continue
                with _weather_api_state_lock:
                    _weather_api_cooldown_until = max(
                        _weather_api_cooldown_until, time.monotonic() + retry_after
                    )
                    _weather_api_cooldown_detail = {
                        "kind": "concurrency",
                        "reason": reason,
                        "rate_limit": ratelimit_headers,
                    }
                raise _build_rate_limit_exception(
                    "concurrency", reason, retry_after, ratelimit_headers
                )

            if attempt < max_retries:
                base_delay = min(
                    WEATHER_API_BACKOFF_MAX_SECONDS,
                    WEATHER_API_BACKOFF_BASE_SECONDS * (2 ** attempt),
                )
                jitter = random.uniform(0.0, base_delay * 0.5)
                time.sleep(base_delay + jitter)
                continue

            short_cooldown = max(
                1.0,
                min(
                    WEATHER_API_CONCURRENCY_EXHAUSTED_COOLDOWN_SECONDS,
                    WEATHER_API_CONCURRENCY_EXHAUSTED_COOLDOWN_MAX_SECONDS,
                ),
            )
            exhausted_reason = reason or f"Quá nhiều yêu cầu đồng thời tới {WEATHER_PROVIDER_NAME}."
            with _weather_api_state_lock:
                _weather_api_cooldown_until = max(
                    _weather_api_cooldown_until, time.monotonic() + short_cooldown
                )
                _weather_api_cooldown_detail = {
                    "kind": "concurrency",
                    "reason": exhausted_reason,
                    "rate_limit": ratelimit_headers,
                }
            raise _build_rate_limit_exception(
                "concurrency",
                exhausted_reason,
                short_cooldown,
                ratelimit_headers,
            )

        if response.status_code in (401, 403):
            raise HTTPException(
                status_code=502,
                detail=(
                    f"{WEATHER_PROVIDER_NAME} từ chối xác thực (HTTP {response.status_code}). "
                    "Vui lòng kiểm tra biến môi trường VISUAL_CROSSING_API_KEY."
                ),
            )

        try:
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            safe_err = _sanitize_secret(str(exc), api_key)
            raise HTTPException(
                status_code=502,
                detail=f"Không lấy được dữ liệu từ {WEATHER_PROVIDER_NAME}: {safe_err}",
            ) from None
        except ValueError:
            raise HTTPException(
                status_code=502,
                detail=f"{WEATHER_PROVIDER_NAME} trả về JSON không hợp lệ.",
            ) from None
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=502,
                detail=f"{WEATHER_PROVIDER_NAME} trả về dữ liệu không hợp lệ.",
            )
        return payload

    raise _build_rate_limit_exception(
        "concurrency",
        f"Không thể hoàn tất yêu cầu tới {WEATHER_PROVIDER_NAME} sau số lần thử lại tối đa.",
        None,
        {},
    )


def _visual_crossing_weather_code(icon: str | None, conditions: str | None = None) -> int:
    key = (icon or "").strip().lower()
    mapping = {
        "clear-day": 0,
        "clear-night": 0,
        "partly-cloudy-day": 2,
        "partly-cloudy-night": 2,
        "cloudy": 3,
        "wind": 2,
        "fog": 45,
        "rain": 61,
        "showers-day": 80,
        "showers-night": 80,
        "sleet": 66,
        "hail": 96,
        "snow": 71,
        "snow-showers-day": 85,
        "snow-showers-night": 85,
        "thunder": 95,
        "thunder-rain": 95,
        "thunder-showers-day": 95,
        "thunder-showers-night": 95,
    }
    if key in mapping:
        return mapping[key]
    low = (conditions or "").strip().lower()
    if "thunder" in low or "storm" in low:
        return 95
    if "snow" in low:
        return 71
    if "drizzle" in low:
        return 51
    if "rain" in low or "shower" in low:
        return 61
    if "fog" in low or "mist" in low or "haze" in low:
        return 45
    if "overcast" in low:
        return 3
    if "cloud" in low:
        return 2
    if "clear" in low or "sunny" in low:
        return 0
    return 2


def _visual_crossing_is_day(current: dict[str, Any], local_dt: datetime | None) -> int:
    icon = str(current.get("icon") or "").lower()
    if icon.endswith("-day"):
        return 1
    if icon.endswith("-night"):
        return 0
    epoch = current.get("datetimeEpoch")
    sunrise = current.get("sunriseEpoch")
    sunset = current.get("sunsetEpoch")
    try:
        if epoch is not None and sunrise is not None and sunset is not None:
            return 1 if float(sunrise) <= float(epoch) <= float(sunset) else 0
    except (TypeError, ValueError):
        pass
    if local_dt is not None:
        return 1 if 6 <= local_dt.hour < 18 else 0
    return 1


def _parse_vc_timestamp(
    day_date: str | None,
    time_str: str | None,
    epoch: Any,
) -> pd.Timestamp | None:
    if epoch is not None:
        try:
            dt_local = datetime.fromtimestamp(float(epoch), ZoneInfo(TIMEZONE)).replace(tzinfo=None)
            return pd.Timestamp(dt_local)
        except (TypeError, ValueError, OverflowError, OSError):
            pass
    if day_date and time_str:
        ts = pd.to_datetime(f"{day_date}T{time_str}", errors="coerce")
        if not pd.isna(ts):
            return pd.Timestamp(ts)
    return None


def _validate_metric_inputs(raw_values: np.ndarray) -> None:
    if raw_values.shape != (168, len(DEFAULT_FEATURES)):
        raise HTTPException(
            status_code=502,
            detail=f"Kích thước dữ liệu đầu vào không hợp lệ: {raw_values.shape}; cần (168, 5).",
        )
    if not np.isfinite(raw_values).all():
        raise HTTPException(
            status_code=502,
            detail="Dữ liệu đầu vào chứa giá trị không hợp lệ (NaN/Inf).",
        )
    pos = {name: idx for idx, name in enumerate(DEFAULT_FEATURES)}
    temps = raw_values[:, pos["temperature_2m"]]
    if np.any(temps < -20.0) or np.any(temps > 60.0):
        raise HTTPException(
            status_code=502,
            detail=(
                "Giá trị nhiệt độ nằm ngoài khoảng đơn vị °C hợp lý cho Hà Nội "
                f"({temps.min():.2f}..{temps.max():.2f})."
            ),
        )
    humidity = raw_values[:, pos["relative_humidity_2m"]]
    if np.any(humidity < 0.0) or np.any(humidity > 100.0):
        raise HTTPException(
            status_code=502,
            detail="Giá trị độ ẩm nằm ngoài khoảng 0..100%.",
        )
    precip = raw_values[:, pos["precipitation"]]
    if np.any(precip < 0.0):
        raise HTTPException(
            status_code=502,
            detail="Giá trị lượng mưa âm không hợp lệ (đơn vị mm).",
        )
    wind = raw_values[:, pos["wind_speed_10m"]]
    if np.any(wind < 0.0):
        raise HTTPException(
            status_code=502,
            detail="Giá trị tốc độ gió âm không hợp lệ (đơn vị km/h).",
        )
    cloud = raw_values[:, pos["cloud_cover"]]
    if np.any(cloud < 0.0) or np.any(cloud > 100.0):
        raise HTTPException(
            status_code=502,
            detail="Giá trị độ che phủ mây nằm ngoài khoảng 0..100%.",
        )


@app.get("/api/weather/current")
def current_weather():
    def produce():
        payload = _visual_crossing(
            "today",
            {
                "include": "current",
                "elements": (
                    "datetime,datetimeEpoch,temp,humidity,precip,windspeed,"
                    "cloudcover,icon,conditions,sunriseEpoch,sunsetEpoch"
                ),
            },
        )
        current = payload.get("currentConditions")
        if not current:
            raise HTTPException(status_code=502, detail="API không trả về currentConditions.")
        today_str = datetime.now(ZoneInfo(TIMEZONE)).date().isoformat()
        ts = _parse_vc_timestamp(today_str, current.get("datetime"), current.get("datetimeEpoch"))
        local_dt = ts.to_pydatetime() if ts is not None else None
        time_iso = (
            local_dt.isoformat(timespec="minutes")
            if local_dt is not None
            else current.get("datetime")
        )
        return {
            "location": "Hà Nội, Việt Nam",
            "latitude": payload.get("latitude", LATITUDE),
            "longitude": payload.get("longitude", LONGITUDE),
            "timezone": payload.get("timezone", TIMEZONE),
            "time": time_iso,
            "temperature_2m": current.get(VISUAL_CROSSING_FEATURE_MAP["temperature_2m"]),
            "relative_humidity_2m": current.get(VISUAL_CROSSING_FEATURE_MAP["relative_humidity_2m"]),
            "precipitation": current.get(VISUAL_CROSSING_FEATURE_MAP["precipitation"]),
            "wind_speed_10m": current.get(VISUAL_CROSSING_FEATURE_MAP["wind_speed_10m"]),
            "cloud_cover": current.get(VISUAL_CROSSING_FEATURE_MAP["cloud_cover"]),
            "weather_code": _visual_crossing_weather_code(
                current.get("icon"), current.get("conditions")
            ),
            "is_day": _visual_crossing_is_day(current, local_dt),
            "source": WEATHER_PROVIDER_NAME,
            "note": f"Điều kiện hiện tại do {WEATHER_PROVIDER_NAME} cung cấp; không phải đầu ra SOFTS.",
        }
    return _cached("current", CURRENT_CACHE_TTL_SECONDS, produce)


@app.get("/api/weather/daily")
def daily_weather():
    def produce():
        today = datetime.now(ZoneInfo(TIMEZONE)).date()
        end_date = today + timedelta(days=4)
        payload = _visual_crossing(
            f"{today.isoformat()}/{end_date.isoformat()}",
            {
                "include": "days",
                "elements": "datetime,datetimeEpoch,tempmax,tempmin,precip,precipprob,windspeed,icon,conditions",
            },
        )
        days = payload.get("days")
        if not days:
            raise HTTPException(status_code=502, detail="API không trả về dự báo theo ngày.")
        items = []
        for day in days[:5]:
            items.append({
                "date": day.get("datetime"),
                "weather_code": _visual_crossing_weather_code(
                    day.get("icon"), day.get("conditions")
                ),
                "temperature_max": day.get("tempmax"),
                "temperature_min": day.get("tempmin"),
                "precipitation_sum": day.get("precip"),
                "precipitation_probability_max": day.get("precipprob"),
                "wind_speed_max": day.get("windspeed"),
            })
        return {
            "location": "Hà Nội, Việt Nam",
            "timezone": payload.get("timezone", TIMEZONE),
            "daily": items,
            "source": WEATHER_PROVIDER_NAME,
            "note": f"Dự báo nhiều ngày do {WEATHER_PROVIDER_NAME} cung cấp, không phải SOFTS.",
        }
    return _cached("daily", DAILY_CACHE_TTL_SECONDS, produce)


def _weather_code_text(code: int | None) -> str:
    if code is None:
        return "Chưa rõ"
    if code == 0:
        return "Trời quang"
    if code in (1, 2):
        return "Ít mây"
    if code == 3:
        return "Nhiều mây"
    if code in (45, 48):
        return "Sương mù"
    if code in (51, 53, 55, 56, 57):
        return "Mưa phùn"
    if code in (61, 63, 65, 66, 67, 80, 81, 82):
        return "Có mưa"
    if code in (71, 73, 75, 77, 85, 86):
        return "Tuyết"
    if code in (95, 96, 99):
        return "Dông"
    return "Biến đổi thời tiết"


@app.get("/api/forecast/ai")
def ai_forecast():
    if _model is None or _scaler is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Mô hình SOFTS chưa sẵn sàng. Hãy đặt checkpoint.pth, scaler.pkl "
                "và config.json vào checkpoints/HanoiWeather_SOFTS_FINAL_168_24/ "
                "rồi khởi động lại dịch vụ. " + (_model_error or "")
            ),
        )

    def produce():
        now_local = datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None, minute=0, second=0, microsecond=0)
        start_date = (now_local - timedelta(hours=180)).date().isoformat()
        end_date = now_local.date().isoformat()
        payload = _visual_crossing(
            f"{start_date}/{end_date}",
            {
                "include": "hours",
                "elements": "datetime,datetimeEpoch,temp,humidity,precip,windspeed,cloudcover",
            },
        )
        days = payload.get("days")
        if not days:
            raise HTTPException(status_code=502, detail="Nguồn thời tiết không trả về chuỗi theo giờ.")

        rows: list[dict[str, Any]] = []
        for day in days:
            day_date = day.get("datetime")
            for hour in day.get("hours") or []:
                ts = _parse_vc_timestamp(day_date, hour.get("datetime"), hour.get("datetimeEpoch"))
                if ts is None:
                    continue
                row_data: dict[str, Any] = {"date": ts}
                for feature in DEFAULT_FEATURES:
                    vc_field = VISUAL_CROSSING_FEATURE_MAP[feature]
                    row_data[feature] = hour.get(vc_field)
                rows.append(row_data)

        if not rows:
            raise HTTPException(status_code=502, detail="Nguồn thời tiết không trả về chuỗi theo giờ.")

        frame = pd.DataFrame(rows)
        for feature in DEFAULT_FEATURES:
            frame[feature] = pd.to_numeric(frame[feature], errors="coerce")

        history = frame.loc[frame["date"] <= pd.Timestamp(now_local)].dropna(subset=["date", *DEFAULT_FEATURES])
        history = history.sort_values("date").drop_duplicates("date", keep="last").tail(168).reset_index(drop=True)
        if len(history) < 168:
            raise HTTPException(
                status_code=502,
                detail=f"Chỉ nhận được {len(history)} giờ dữ liệu; cần đúng 168 giờ liên tục.",
            )
        expected = pd.date_range(end=history["date"].iloc[-1], periods=168, freq="h")
        if not pd.DatetimeIndex(history["date"]).equals(expected):
            raise HTTPException(status_code=502, detail="Dữ liệu đầu vào không liên tục theo giờ; không thể dự báo an toàn.")

        raw_values = history[DEFAULT_FEATURES].to_numpy(dtype=np.float64)
        _validate_metric_inputs(raw_values)
        scaled = _scaler.transform(raw_values).astype(np.float32)
        # Match the time-marker transform used by the SOFTS training Dataset_Custom.
        from utils.timefeatures import time_features
        time_marks = time_features(pd.to_datetime(history["date"].values), freq="h").transpose(1, 0)

        x = torch.from_numpy(scaled).unsqueeze(0).to(DEVICE)
        x_mark = torch.as_tensor(time_marks, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with _model_lock, torch.inference_mode():
            prediction_scaled = _model(x, x_mark, None, None).detach().cpu().numpy()[0]

        prediction = _scaler.inverse_transform(prediction_scaled).astype(float)
        pos = {name: idx for idx, name in enumerate(DEFAULT_FEATURES)}
        prediction[:, pos["precipitation"]] = np.maximum(prediction[:, pos["precipitation"]], 0)
        prediction[:, pos["wind_speed_10m"]] = np.maximum(prediction[:, pos["wind_speed_10m"]], 0)
        prediction[:, pos["relative_humidity_2m"]] = np.clip(prediction[:, pos["relative_humidity_2m"]], 0, 100)
        prediction[:, pos["cloud_cover"]] = np.clip(prediction[:, pos["cloud_cover"]], 0, 100)

        last_input_time = pd.Timestamp(history["date"].iloc[-1])
        forecast_times = [
            (last_input_time + pd.Timedelta(hours=i)).isoformat(timespec="minutes")
            for i in range(1, 25)
        ]
        forecast_rows = []
        for i, forecast_time in enumerate(forecast_times):
            row = {"time": forecast_time}
            for j, feature in enumerate(DEFAULT_FEATURES):
                row[feature] = round(float(prediction[i, j]), 4)
            forecast_rows.append(row)

        return {
            "location": "Hà Nội, Việt Nam",
            "generated_at": datetime.now(ZoneInfo(TIMEZONE)).isoformat(timespec="seconds"),
            "last_input_time": last_input_time.isoformat(timespec="minutes"),
            "input_hours": 168,
            "forecast_hours": 24,
            "forecast": forecast_rows,
            "source": f"{WEATHER_PROVIDER_NAME} (past 168 hours) + SOFTS",
            "training_data_end": _config.get("data_end", "2025-12-31"),
            "note": (
                "Đây là dự báo thử nghiệm của SOFTS. Mô hình được huấn luyện trên ERA5 đến cuối năm 2025; "
                f"đầu vào gần hiện tại đến từ {WEATHER_PROVIDER_NAME}, nên khác nguồn và có thể có sai lệch miền dữ liệu. "
                "Không dùng thay thế cảnh báo khí tượng chính thức."
            ),
        }
    return _cached("ai_forecast", AI_FORECAST_CACHE_TTL_SECONDS, produce)


@app.get("/api/forecast/metrics")
def model_metrics():
    return {
        "model": "SOFTS",
        "evaluation": "historical test split",
        "metrics": [
            {"feature": "temperature_2m", "label": "Nhiệt độ", "unit": "°C", "mae": 1.3154, "rmse": 1.8124},
            {"feature": "relative_humidity_2m", "label": "Độ ẩm", "unit": "%", "mae": 5.5028, "rmse": 7.4068},
            {"feature": "precipitation", "label": "Lượng mưa", "unit": "mm", "mae": 0.2441, "rmse": 0.7633},
            {"feature": "wind_speed_10m", "label": "Tốc độ gió", "unit": "km/h", "mae": 2.3621, "rmse": 3.1688},
            {"feature": "cloud_cover", "label": "Độ che phủ mây", "unit": "%", "mae": 18.2652, "rmse": 25.6142},
        ],
        "dino_note": "Thí nghiệm encoder DINOv3 có MAE cao hơn SOFTS gốc ở cả 5 biến trong cấu hình đã thử; xem kết quả nghiên cứu trong repository.",
        "warning": "Các chỉ số là backtest lịch sử, không phải độ chính xác được bảo đảm cho dự báo trực tiếp.",
    }


@app.get("/api/weather/code/{code}")
def weather_code(code: int):
    return {"code": code, "description": _weather_code_text(code)}

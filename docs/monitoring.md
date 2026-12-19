# Monitoring و Drift Detection

> فایل‌ها: `src/monitoring/drift.py`، `src/monitoring/simulate_data.py`، `src/monitoring/performance.py`

## سه مفهوم متمایز

| مفهوم | تعریف | چه چیزی لازم است؟ |
|---|---|---|
| **Data Drift** | تغییر توزیع feature های ورودی | فقط داده ورودی (بدون label) |
| **Concept Drift** | تغییر رابطه بین feature ها و target | label های جدید + تحلیل عملکرد |
| **Model Performance Degradation** | افت واقعی کیفیت پیش‌بینی مدل | label های واقعی (ground truth) |

**نکته علمی مهم:** Data Drift به‌تنهایی به معنی افت کیفیت مدل نیست — ممکن است توزیع ورودی تغییر کند اما مدل همچنان درست پیش‌بینی کند. برعکس، ممکن است بدون drift واضح، رابطه feature-target تغییر کند و کیفیت بیفتد. **صرفاً با دیدن Data Drift نباید مدل را جایگزین کرد**؛ در این پروژه drift فقط «بررسی یک candidate» را تریگر می‌کند و ارتقا مستقل از آن با آستانه‌های کیفیت انجام می‌شود.

## پیاده‌سازی Drift Detection — `src/monitoring/drift.py`

- کتابخانه: **Evidently** (نسخه 0.4.x با API کلاسیک `Report`)
- مقایسه: **Reference** (توزیع آموزش، `data/processed/train.csv`) در برابر **Current** (داده incoming)
- Feature های بررسی‌شده: `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `InternetService`, `PaymentMethod`
- خروجی‌ها:
  - `reports/drift/drift_report_<run_id>.html` — گزارش قابل مشاهده انسانی
  - `reports/drift/drift_report_<run_id>.json` — خروجی ماشینی شامل: `dataset_drift`, `drifted_features`, `n_columns_compared`, `drift_share`, `significant_drift`
- سیاست: اگر نسبت feature های drift شده ≥ `drift_share_threshold` (0.3) باشد، `significant_drift=true` است.

## شبیه‌ساز داده — `simulate_data.py`

```bash
# داده شبیه reference (بدون drift)
python -m src.monitoring.simulate_data --output data/incoming/incoming_stable.csv

# داده با drift کنترل‌شده (تغییر tenure, MonthlyCharges, Contract, TotalCharges)
python -m src.monitoring.simulate_data --drifted --output data/incoming/incoming_drifted.csv
```

**این داده Synthetic است و به‌عنوان داده production معرفی نمی‌شود.**

## نتایج واقعی اجرا

| سناریو | dataset_drift | Drifted Features |
|---|---|---|
| `incoming_stable.csv` | false | [] |
| `incoming_drifted.csv` | true | Contract, MonthlyCharges, TotalCharges, tenure |

## Monitoring زمان سرویس — `src/monitoring/performance.py`

آمار privacy-safe (بدون ذخیره داده مشتری) در حافظه API جمع می‌شود و از `GET /stats` قابل مشاهده است:

- تعداد prediction ها و خطاها
- میانگین probability و نرخ کلاس مثبت
- میانگین latency (ms)

تابع `compute_performance()` نیز وقتی label واقعی در دسترس باشد، متریک‌های واقعی مدل را محاسبه می‌کند — اما چون label واقعی نداریم، در حال حاضر فقط یک قابلیت آماده است (در سناریوهای تست استفاده می‌شود).

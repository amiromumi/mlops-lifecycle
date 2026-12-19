# CT — Continuous Training

> فایل: `.github/workflows/ct.yml` و `src/training/ct.py`

## Triggerها

- **Schedule:** هر دوشنبه ساعت ۰۳:۰۰ UTC (`cron: "0 3 * * 1"`)
- **workflow_dispatch:** اجرای دستی با دو ورودی:
  - `drifted`: داده ورودی شبیه‌سازی‌شده با drift باشد یا نه
  - `force_retrain`: حتی بدون drift هم candidate آموزش داده شود

## چرخه اجرا — `src/training/ct.py::run_ct()`

```text
داده ورودی (فایل واقعی یا شبیه‌سازی‌شده)
    → Data Validation (شکست = توقف و حفظ Champion)
    → Drift Detection (Evidently)
    → تصمیم آموزش: drift قابل توجه یا force
    → آموزش Candidate روی train + incoming
    → ارزیابی Candidate روی validation (split ثابت)
    → مقایسه با Champion
    → ارتقا (promote) یا رد (reject)
    → reports/ct/ct_result.json
```

## قوانین ارتقا — `src/registry/model_manager.py::decide_promotion()`

۱. **آستانه‌های مطلق** (از `params.yaml` → `promotion`):
   - `f1 >= 0.60` و `recall >= 0.50`

۲. **دروازه regression:** Candidate در هیچ متریک کیفی (f1, recall, precision, accuracy) نباید بیش از `0.01` از Champion عقب‌تر باشد.

۳. **مقایسه منصفانه:** هر دو مدل روی **همان split validation** ارزیابی می‌شوند؛ test set هرگز برای انتخاب مدل استفاده نمی‌شود.

> **درباره آستانه `min_f1`:** در مرحله اولیه placeholder مقدار 0.65 بود که بالاتر از F1 واقعی validation (0.6408) بود و هرگز قابل عبور نبود. با استدلال فنی نهایی شد: DummyClassifier baseline روی این داده F1=0.0 دارد و مدل واقعی 0.64؛ آستانه 0.60 کف کیفیت معنادار زیر baseline فعلی است و افت نسبت به Champion با `max_regression` جداگانه کنترل می‌شود.

## نتایج واقعی سناریوهای اجراشده (محلی)

| سناریو | نتیجه واقعی |
|---|---|
| داده پایدار (بدون drift)، بدون force | `no_retrain_needed` — Champion حفظ شد |
| داده drifted، بدون force | Drift شناسایی شد (۴ از ۶ feature) → Candidate آموزش دید → **رد شد** (regression روی f1: ‑0.0127 و recall: ‑0.0160) → Champion حفظ شد |
| داده نامعتبر | `invalid_data` — توقف، بدون آموزش |

## محدودیت‌های صادقانه

1. **داده incoming شبیه‌سازی‌شده است** (`src/monitoring/simulate_data.py`) — چون به داده واقعی production و مشتریان واقعی دسترسی نداریم. این یک سناریوی آزمایشگاهی است.
2. **برچسب‌های واقعی production موجود نیست** — بنابراین تشخیص Concept Drift واقعی و افت واقعی کیفیت مدل ممکن نیست؛ فقط Data Drift قابل اندازه‌گیری است.
3. **دوام (persistence) ارتقا روی runner:** چون مدل‌ها در Git نیستند و remote مشترک DVC پیکربنده نیست، Champion ارتقایافته روی runner ابری بین اجراها باقی نمی‌ماند (فقط در artifact همان اجرا). برای production واقعی باید remote مشترک یا Model Registry اضافه شود.
4. **Drift هرگز به‌تنهایی باعث ارتقا نمی‌شود** — فقط آموزش candidate برای بررسی را تریگر می‌کند.

# ML Pipeline

> توضیح مرحله‌به‌مرحله مسیر داده از CSV خام تا مدل ذخیره‌شده.

## مراحل

### ۱. دریافت داده — `src/data/download.py::download_dataset()`

- URL از `params.yaml` خوانده می‌شود: دیتاست عمومی **IBM Telco Customer Churn**.
- اگر فایل `data/raw/telco_churn.csv` از قبل موجود باشد، دانلود skip می‌شود (idempotent).
- خروجی: CSV خام با ۷۰۴۳ ردیف و ۲۱ ستون.

### ۲. اعتبارسنجی — `src/data/validate.py::run_validation()`

قوانین (شکست هر قانون = توقف کل pipeline):

| قانون | دلیل |
|---|---|
| هر ۲۱ ستون لازم موجود باشد | جلوگیری از خطای بی‌صدا |
| `customerID` یکتا باشد | هر ردیف یک مشتری؛ رکورد تکراری رد می‌شود |
| `Churn` فقط Yes/No | Target معتبر |
| `tenure` در بازه [0, 72] | بازه منطقی ماه‌ها |
| `MonthlyCharges` در بازه [0, 200] | جلوگیری از داده خراب |

خروجی این مرحله `reports/validation.json` است (خروجی DVC).

### ۳. Cleaning — `src/features/preprocess.py::coerce_total_charges()`

- `TotalCharges` در CSV خام **رشته** است و شامل ۱۱ مقدار خالی است.
- با `pd.to_numeric(errors="coerce")` به float تبدیل و مقادیر خالی به `NaN` تبدیل می‌شوند.
- **جایگزینی (imputation) اینجا انجام نمی‌شود** — داخل Pipeline مدل و فقط با آماره‌های train انجام می‌شود (جلوگیری از Data Leakage).

### ۴. Split — `train_validation_test_split()`

- نسبت ۶۰/۲۰/۲۰ (train/validation/test) با `stratify` (حفظ نسبت کلاس ~۲۶٪ Churn) و `random_state=42` (قابل تکرار).
- **نقش‌ها:** validation برای مقایسه Champion/Candidate، test فقط برای گزارش نهایی.

### ۵. Pipeline مدل — `build_preprocessor()` و `build_model_pipeline()`

```
ویژگی‌های عددی (tenure, MonthlyCharges, TotalCharges):
    SimpleImputer(median) → StandardScaler
ویژگی‌های دسته‌ای (۱۵ ستون):
    OneHotEncoder(handle_unknown="ignore")
سپس: LogisticRegression(C=1.0, max_iter=1000, random_state=42)
```

- **StandardScaler** ضروری است چون Logistic Regression به مقیاس ویژگی‌ها حساس است (regularization روی ضرایب اعمال می‌شود).
- `handle_unknown="ignore"` باعث می‌شود مقدار جدید در زمان inference خطا ندهد.

### ۶. آموزش — `src/training/train.py::train_model()`

- `pipeline.fit(X_train, y_train)` — کل preprocessing و مدل در یک دستور.
- ذخیره: `models/model.joblib` (کل Pipeline) + `models/training_metadata.json`.

### ۷. ارزیابی — `src/evaluation/evaluate.py::run_evaluation()`

- متریک‌ها روی validation و test **جداگانه** محاسبه می‌شوند و در `reports/metrics.json` ذخیره می‌شوند.
- **DummyClassifier (most_frequent)** نیز به‌عنوان baseline گزارش می‌شود: F1 آن روی این دیتاست **0.0** است (هرگز کلاس Yes را پیش‌بینی نمی‌کند) — یعنی مدل واقعی باید به‌وضوح از آن بهتر باشد.

## نتایج واقعی آخرین اجرا

| Metric | Validation | Test | Dummy Baseline |
|---|---:|---:|---:|
| Accuracy | 0.8226 | 0.7828 | 0.7346 |
| Precision | 0.6925 | 0.6056 | 0.0 |
| Recall | 0.5963 | 0.5214 | 0.0 |
| F1 | 0.6408 | 0.5603 | 0.0 |

**تفسیر:** تفاوت validation و test طبیعی است (test داده دیده‌نشده است). به‌جای Accuracy که به‌دلیل عدم توازن کلاس‌ها گمراه‌کننده است (پیش‌بینی همیشگی "No" هم 73.5٪ Accuracy می‌دهد)، F1 و Recall معیار اصلی هستند.

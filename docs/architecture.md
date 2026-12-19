# معماری پروژه (Architecture)

> این سند معماری کلی پروژه `mlops-lifecycle` و ارتباط اجزا را توضیح می‌دهد.

## نمای کلی

این پروژه چرخه عمر یک مدل Machine Learning را از دریافت داده تا سرویس‌دهی پوشش می‌دهد:

```text
                    Developer
                        |
                        v
                 GitHub Repository
                        |
                        v
                  Pull Request
                        |
                        v
              GitHub Actions - CI
                        |
             +----------+----------+
             |                     |
          Code Checks          Unit Tests
             |                     |
             +----------+----------+
                        |
                        v
                 ML Pipeline (DVC)
                        |
              +---------+---------+
              |                   |
         Data Validation      Preprocessing
              |                   |
              +---------+---------+
                        |
                        v
                    Training
                        |
                        v
                    Evaluation
                        |
                        v
                 Model Promotion
                        |
                        v
                 Model Artifact (Champion)
                        |
                        v
                FastAPI Application
                        |
                        v
                  Docker Image
                        |
                        v
                       GHCR
```

## اجزای اصلی

| جزء | فایل/مسیر | مسئولیت |
|---|---|---|
| پیکربندی | `params.yaml`, `src/config.py` | تنظیمات مرکزی: URL داده، نسبت split، هایپرپارامترها، آستانه‌های ارتقا |
| دریافت داده | `src/data/download.py` | دانلود دیتاست عمومی IBM Telco |
| اعتبارسنجی داده | `src/data/validate.py` | بررسی schema، یکتایی customerID، مقادیر مجاز |
| پیش‌پردازش | `src/features/preprocess.py` | Cleaning، split سه‌تایی، ساخت Pipeline مدل |
| آموزش | `src/training/train.py` | آموزش Logistic Regression با seed ثابت |
| ارزیابی | `src/evaluation/evaluate.py` | متریک‌ها + Confusion Matrix + Dummy baseline |
| Continuous Training | `src/training/ct.py` | چرخه داده جدید → Drift → Candidate → Promotion |
| Drift Detection | `src/monitoring/drift.py` | گزارش Evidently (HTML + JSON) |
| شبیه‌ساز داده | `src/monitoring/simulate_data.py` | تولید داده synthetic پایدار/drift شده |
| Model Registry | `src/registry/model_manager.py` | منطق Champion/Candidate و ارتقا |
| سروینگ | `src/api/main.py` | FastAPI: health, predict, model/info, stats |
| نسخه‌بندی | `dvc.yaml`, `dvc.lock` | Pipeline قابل بازتولید با DVC |
| CI | `.github/workflows/ci.yml` | Lint + تست + اعتبارسنجی پیکربندی |
| CT | `.github/workflows/ct.yml` | آموزش زمان‌بندی‌شده/دستی |
| CD | `.github/workflows/cd.yml` | Build + Smoke Test + انتشار در GHCR |

## دو جریان مستقل

### جریان توسعه (CI)

با هر Pull Request یا push به `main` اجرا می‌شود: کیفیت کد (ruff)، تست‌های unit/integration/API و اعتبارسنجی فایل‌های پیکربندی. CI عمداً مدل production آموزش نمی‌دهد — سبک و سریع است.

### جریان آموزش و مانیتورینگ (CT)

```text
              New Incoming Data
                       |
                       v
                Data Validation
                       |
                       v
                Drift Detection
                       |
                       v
                Model Retraining (Candidate)
                       |
                       v
              Champion vs Candidate
                       |
                +------+------+
                |             |
             Accepted       Rejected
                |             |
                v             v
          Model Promotion   Keep Champion
```

**نکته مهم:** این دو جریان ارتباط دارند (هر دو از همان کد `src/` استفاده می‌کنند) اما مسئولیت‌شان متفاوت است: CI کیفیت **کد** را تضمین می‌کند، CT کیفیت **مدل** را.

## تصمیم‌های معماری مهم

1. **Pipeline واحد scikit-learn**: پیش‌پردازش (imputation, scaling, one-hot) و مدل در یک artifact ذخیره می‌شوند تا در سروینگ هیچ preprocessing مجدد و ناسازگاری رخ ندهد و Data Leakage رخ ندهد.
2. **سه split مجزا**: train (آموزش)، validation (تصمیم ارتقا/انتخاب مدل)، test (ارزیابی نهایی — هرگز برای انتخاب مدل استفاده نمی‌شود).
3. **Champion/Candidate فایل‌محور**: به‌جای Model Registry سنگین، از ساختار ساده `models/champion` + `metadata.json` استفاده شده که version، متریک‌ها، git commit و hash مدل را ثبت می‌کند.
4. **Drift ≠ ارتقا**: تشخیص Data Drift فقط «آموزش یک candidate برای بررسی» را تریگر می‌کند؛ ارتقا تنها با عبور از آستانه‌های کیفیت (`params.yaml` → `promotion`) انجام می‌شود.

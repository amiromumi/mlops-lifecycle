# mlops-lifecycle

<div dir="rtl">

پروژه آموزشی و مهندسی **End-to-End MLOps** برای پیش‌بینی ریزش مشتری (Customer Churn) — از دریافت داده تا آموزش، ارزیابی، مانیتورینگ Drift، ارتقای مدل و سرویس‌دهی با FastAPI و Docker.

این repository نشان می‌دهد چرخه عمر یک مدل Machine Learning با ابزارهای DevOps (CI/CD، Docker، Automation) به‌صورت قابل بازتولید و قابل دفاع مدیریت می‌شود.

## فهرست

1. [هدف پروژه](#هدف-پروژه)
2. [مسئله Machine Learning](#مسئله-machine-learning)
3. [Dataset و Model](#dataset-و-model)
4. [معماری کلی](#معماری-کلی)
5. [توضیح اجزا](#توضیح-اجزا)
6. [ساختار Repository](#ساختار-repository)
7. [نصب و راه‌اندازی](#نصب-و-راه-اندازی)
8. [اجرای محلی](#اجرای-محلی)
9. [اجرای تست‌ها](#اجرای-تستها)
10. [اجرای DVC](#اجرای-dvc)
11. [اجرای سناریوهای Drift و CT](#اجرای-سناریوهای-drift-و-ct)
12. [اجرای API و Docker Compose](#اجرای-api-و-docker-compose)
13. [GitHub Actions (CI/CT/CD)](#github-actions-cictcd)
14. [انتشار Image در GHCR](#انتشار-image-در-ghcr)
15. [نتایج واقعی](#نتایج-واقعی)
16. [محدودیت‌های پروژه](#محدودیتهای-پروژه)
17. [مسیر توسعه آینده](#مسیر-توسعه-آینده)

---

## هدف پروژه

یک DevOps Engineer که در حال یادگیری MLOps است، باید بتواند با بررسی این repository به این سؤال‌ها جواب بدهد:

- داده از کجا می‌آید و چگونه اعتبارسنجی می‌شود؟
- مدل چگونه آموزش می‌بیند و نسخه آن چگونه مدیریت می‌شود؟
- CI چه چیزی را چک می‌کند و CT چه زمانی مدل را دوباره آموزش می‌دهد؟
- Drift چگونه شناسایی می‌شود و مدل جدید چگونه با مدل فعلی مقایسه می‌شود؟
- مدل تأییدشده چگونه از طریق API سرویس‌دهی و Dockerize می‌شود؟

## مسئله Machine Learning

**پیش‌بینی ریزش مشتری (Churn Prediction):** با توجه به اطلاعات یک مشتری (قرارداد، سابقه، هزینه‌ها، سرویس‌ها)، احتمال اینکه مشتری شرکت را ترک کند پیش‌بینی می‌شود. این یک مسئله **Binary Classification** است با Target ستون `Churn` (Yes/No).

**چرا Accuracy کافی نیست؟** فقط حدود ۲۶٪ مشتری‌ها ریزش دارند؛ مدلی که همیشه «No» بگوید ۷۳.۵٪ Accuracy دارد اما بی‌فایده است. بنابراین معیارهای اصلی **F1** و **Recall** هستند.

## Dataset و Model

| مورد | مقدار |
|---|---|
| Dataset | [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) |
| حجم | ۷۰۴۳ رکورد، ۲۱ ستون |
| نوع داده | mixed (عددی و دسته‌ای) |
| Target | `Churn` (Yes/No) |
| مدل | **Logistic Regression** (scikit-learn Pipeline) |
| مجوز داده | دیتاست عمومی IBM برای مقاصد آموزشی است؛ برای استفاده تجاری باید مجوز جداگانه بررسی شود |

**نکته:** دیتاست و مدل‌ها به‌عمد در Git نیستند و با **DVC** نسخه‌بندی می‌شوند.

## معماری کلی

```text
        Developer → GitHub Repo → Pull Request
                                          |
                                  GitHub Actions CI
                              (lint + tests + config)
                                          |
                                  DVC ML Pipeline
                download → validate → preprocess → train → evaluate
                                          |
                              Champion / Candidate Promotion
                                          |
                          (CT: زمان‌بندی‌شده یا دستی)
                                          |
                                  FastAPI Application
                                          |
                                Docker Image → GHCR
```

دو جریان مستقل اما مرتبط:

- **CI** (جریان توسعه): کیفیت کد را تضمین می‌کند.
- **CT** (جریان آموزش): کیفیت مدل را — داده جدید → validation → drift → candidate → مقایسه با champion → ارتقا یا رد.

جزئیات کامل: [docs/architecture.md](docs/architecture.md)

## توضیح اجزا

| جزء | چیست و چرا؟ | ورودی | خروجی |
|---|---|---|---|
| **ML Pipeline** | زنجیره آموزش: validation جلوگیری از داده خراب، split سه‌تایی جلوگیری از leakage، Pipeline واحد scikit-learn | CSV خام | `model.joblib` + `metrics.json` |
| **DVC** | نسخه‌بندی داده/مدل حجیم؛ `dvc.lock` وضعیت دقیق هر stage را ثبت می‌کند | کد + داده + params | کش قابل بازتولید |
| **CI** | با هر PR/push: ruff، ۴۸ تست، اعتبارسنجی YAML | کد | pass/fail روی PR |
| **CT** | چرخه آموزش مستمر: داده incoming (شبیه‌سازی‌شده) → drift → candidate → promotion gate | داده جدید | `ct_result.json` + Champion جدید یا رد |
| **Monitoring** | تشخیص Data Drift با Evidently + آمار سرویس (latency، تعداد، probability) | reference + current | گزارش HTML/JSON |
| **FastAPI** | سروینگ مدل Champion (نه Candidate!) با Pydantic validation | JSON مشتری | prediction + probability |
| **Docker** | image سبک (python:3.12-slim)، non-root، healthcheck، مدل داخل image | Dockerfile | image قابل اجرا |
| **CD** | build → smoke test → انتشار در GHCR با تگ‌های `latest` / `vX.Y.Z` / `sha-<commit>` | git tag | image در GHCR |

مستندات تفصیلی هر بخش در پوشه [`docs/`](docs/) (فارسی):
[ml-pipeline](docs/ml-pipeline.md) · [dvc](docs/dvc.md) · [ci](docs/ci.md) · [ct](docs/ct.md) · [monitoring](docs/monitoring.md) · [cd](docs/cd.md) · [troubleshooting](docs/troubleshooting.md)

## ساختار Repository

```text
mlops-lifecycle/
├── .github/workflows/     # ci.yml, ct.yml, cd.yml
├── data/
│   ├── raw/               # دیتاست خام (DVC، نه Git)
│   ├── processed/         # split ها (DVC)
│   └── incoming/          # داده incoming شبیه‌سازی‌شده
├── models/
│   ├── champion/          # مدل تأییدشده + metadata
│   └── candidate/         # مدل کاندید CT
├── reports/
│   ├── metrics.json       # متریک‌ها (در Git)
│   ├── drift/             # گزارش‌های Evidently
│   └── ct/                # نتیجه چرخه‌های CT
├── src/
│   ├── config.py          # خواندن params.yaml
│   ├── data/              # download, validate
│   ├── features/          # preprocess (split + pipeline)
│   ├── training/          # train, ct
│   ├── evaluation/        # evaluate
│   ├── monitoring/        # drift, simulate_data, performance
│   ├── registry/          # model_manager (champion/candidate)
│   └── api/               # FastAPI
├── tests/
│   ├── unit/              # تست‌های واحد (fixture قطعی)
│   ├── integration/       # سناریوهای کامل CT
│   └── api/               # تست endpoint ها
├── docs/                  # مستندات فارسی
├── dvc.yaml / dvc.lock / params.yaml
├── Dockerfile / docker-compose.yml / .dockerignore
└── requirements.txt / requirements-dev.txt / pyproject.toml
```

## نصب و راه‌اندازی

```bash
git clone <repo-url> && cd mlops-lifecycle
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt
```

## اجرای محلی

اجرای گام‌به‌گام:

```bash
python -m src.data.download        # دانلود دیتاست
python -m src.data.validate        # اعتبارسنجی
python -m src.features.preprocess  # split ها
python -m src.training.train       # آموزش
python -m src.evaluation.evaluate  # ارزیابی
python -m src.registry.model_manager  # bootstrap مدل champion
```

یا همه‌چیز با یک دستور DVC (بخش بعد).

## اجرای تست‌ها

```bash
ruff check .          # lint
python -m pytest tests  # همه ۴۸ تست
```

تست‌ها به اینترنت و دیتاست واقعی نیاز ندارند — از fixture های synthetic قطعی استفاده می‌کنند.

## اجرای DVC

```bash
dvc repro          # اجرای pipeline (فقط stage های تغییر یافته)
dvc dag            # گراف مراحل
dvc status         # وضعیت نسبت به dvc.lock
dvc metrics show   # متریک‌ها
dvc push           # آپلود به remote محلی (اگر پیکربندی شده)
```

جزئیات remote و محدودیت‌های آن: [docs/dvc.md](docs/dvc.md)

## اجرای سناریوهای Drift و CT

```bash
# تولید داده شبیه‌سازی‌شده
python -m src.monitoring.simulate_data --output data/incoming/incoming_stable.csv
python -m src.monitoring.simulate_data --drifted --output data/incoming/incoming_drifted.csv

# گزارش drift
python -m src.monitoring.drift --current data/incoming/incoming_drifted.csv

# چرخه کامل CT (داده پایدار → بدون retrain غیرضروری)
python -m src.training.ct --incoming data/incoming/incoming_stable.csv --no-force

# چرخه CT با داده drifted (drift → آموزش candidate → مقایسه → ارتقا/رد)
python -m src.training.ct --incoming data/incoming/incoming_drifted.csv --no-force

# نتیجه
cat reports/ct/ct_result.json
```

## اجرای API و Docker Compose

**اجرای مستقیم (توسعه):**

```bash
uvicorn src.api.main:app --reload --port 8000
```

**اجرای با Docker Compose:**

```bash
docker compose up --build
```

**آزمایش API:**

```bash
curl http://localhost:8000/health
curl http://localhost:8000/model/info
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":1,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":95.0,"TotalCharges":95.0}'
# → {"prediction":1,"prediction_label":"Yes","probability":0.652353,"model_version":1}
```

مستندات تعاملی: `http://localhost:8000/docs`

## GitHub Actions (CI/CT/CD)

| Workflow | فایل | Trigger | کار |
|---|---|---|---|
| **CI** | `ci.yml` | PR/push به `main` | ruff + ۴۸ تست + اعتبارسنجی configs + `dvc dag` |
| **CT** | `ct.yml` | زمان‌بندی هفتگی + دستی | `dvc repro` → bootstrap champion → داده incoming → چرخه CT → upload گزارش‌ها |
| **CD** | `cd.yml` | تگ `v*.*.*` | build → smoke test (health + predict واقعی) → push به GHCR |

CI با هر commit اجرا نمی‌شود که CT هم اجرا شود — این دو عمداً جدا هستند.

## انتشار Image در GHCR

```bash
git tag v1.0.0
git push origin v1.0.0   # workflow cd.yml اجرا می‌شود
```

Tag های منتشرشده: `latest`، `v1.0.0`، `sha-<commit>`

احراز هویت با `GITHUB_TOKEN` و permission حداقلی (`packages: write`). نیازی به secret دستی نیست.

## نتایج واقعی

**ارزیابی مدل (آخرین اجرای واقعی):**

| Metric | Validation | Test | Dummy Baseline |
|---|---:|---:|---:|
| Accuracy | 0.8226 | 0.7828 | 0.7346 |
| Precision | 0.6925 | 0.6056 | 0.0 |
| Recall | 0.5963 | 0.5214 | 0.0 |
| F1 | 0.6408 | 0.5603 | 0.0 |

**Drift Detection (اجرا واقعی):** داده پایدار → بدون drift؛ داده drifted → ۴ از ۶ feature درفت (Contract, MonthlyCharges, TotalCharges, tenure).

**CT (اجرا واقعی):** سناریوی drifted → candidate آموزش دید اما به‌دلیل regression (f1: ‑0.0127) **رد شد** و Champion (نسخه ۱) حفظ شد — درست همان‌طور که باید.

**تست‌ها:** ۴۸ تست (unit + integration + API) همگی موفق.

**Docker:** smoke test کامل (health، model/info، predict، ورودی نامعتبر 422، stats) روی container واقعی اجرا و تأیید شد.

## محدودیت‌های پروژه

این موارد صادقانه اعلام می‌شوند:

1. **داده incoming شبیه‌سازی‌شده است** — به داده واقعی production دسترسی نداریم؛ CT یک سناریوی آزمایشگاهی واقعی است، نه بازآموزی روی داده واقعی.
2. **برچسب production موجود نیست** — بنابراین Concept Drift واقعی و افت واقعی کیفیت قابل اندازه‌گیری نیست؛ فقط Data Drift پیاده شده.
3. **DVC remote محلی است** — runner ابری به آن دسترسی ندارد؛ CI/CT دیتاست را از URL عمومی مجدداً دریافت می‌کنند. sync بین محیط‌ها فقط با remote مشترک (S3 و...) ممکن است که پیکربندی نشده.
4. **Deployment واقعی production انجام نشده** — فقط Image Publishing به GHCR + smoke test. سرور production وجود ندارد.
5. **دوام Champion روی runner ابری** — مدل ارتقایافته در CT ابری بین اجراها باقی نمی‌ماند (نیاز به remote مشترک یا Model Registry دارد).
6. **یک مدل (Logistic Regression)** — Random Forest به‌عنوان مدل دوم پس از پایدار شدن کل زنجیره قابل افزودن است.

## مسیر توسعه آینده

- [ ] Remote مشترک DVC (S3 / Azure Blob) + GitHub Secrets برای sync واقعی
- [ ] مدل دوم (Random Forest) و انتخاب خودکار بهترین
- [ ] MLflow برای experiment tracking و Model Registry سبک
- [ ] جمع‌آوری label واقعی (feedback loop) برای تشخیص Concept Drift
- [ ] Deployment واقعی (Kubernetes / Cloud Run) بعد از تسلط بر Docker Compose
- [ ] Pin کردن GitHub Actions به SHA مشخص
- [ ] Alerting (Slack/Email) روی drift قابل توجه

---

</div>

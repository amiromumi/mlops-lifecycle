# DVC — نسخه‌بندی داده و Pipeline

> DVC چیست؟ ابزاری برای نسخه‌بندی داده و مدل‌های حجیم، شبیه Git اما برای فایل‌های بزرگ. Git فقط `dvc.yaml`، `dvc.lock` و فایل‌های کوچک متادیتا را نگه می‌دارد؛ خود داده/مدل در cache و remote ذخیره می‌شود.

## Pipeline تعریف‌شده — `dvc.yaml`

```text
download_data → validate_data → preprocess_data → train_model → evaluate_model
```

هر stage دارای `cmd` (دستور)، `deps` (وابستگی‌ها)، `params` (پارامترها) و `outs` (خروجی‌ها) است:

| Stage | خروجی |
|---|---|
| `download_data` | `data/raw/telco_churn.csv` |
| `validate_data` | `reports/validation.json` |
| `preprocess_data` | `data/processed/` |
| `train_model` | `models/model.joblib`, `models/training_metadata.json` |
| `evaluate_model` | `reports/metrics.json` (metric، بدون cache) |

## مکانیزم caching

- DVC برای هر فایل خروجی، **hash محتوا** (md5) محاسبه می‌کند و در `dvc.lock` ثبت می‌کند.
- با `dvc repro`، هر stage‌ای که ورودی‌ها (کد، داده، params) آن تغییر نکرده باشد **skip** می‌شود.
- فایل‌ها در `.dvc/cache` به‌صورت content-addressable نگهداری می‌شوند (مثل layer های Docker).

## Remote Storage

- **Local remote** این پروژه در `D:/dvc-storage/mlops-lifecycle` پیکربندی شده است.
- مسیر remote در `.dvc/config.local` ذخیره می‌شود که **در Git نیست** (خودکار ignore می‌شود) — پس مسیر سیستم توسعه شما وارد repository نمی‌شود.

```bash
dvc remote add --local storage D:/dvc-storage/mlops-lifecycle
dvc remote default --local storage
```

## دستورات اصلی

```bash
dvc repro          # اجرای pipeline (فقط stage های تغییر یافته)
dvc dag            # نمایش گراف وابستگی مراحل
dvc status         # بررسی وضعیت نسبت به dvc.lock
dvc metrics show   # نمایش متریک‌ها از reports/metrics.json
dvc push           # آپلود خروجی‌ها به remote
dvc pull           # دریافت خروجی‌ها از remote
```

## محدودیت مهم برای GitHub Actions

- **Local remote سیستم توسعه، در GitHub Hosted Runner قابل دسترس نیست.**
- بنابراین CI و CT روی runner ابری دیتاست را از **URL عمومی** دوباره دریافت می‌کنند (`dvc repro` از ابتدا اجرا می‌شود — مرحله `download_data` این کار را انجام می‌دهد).
- برای sync واقعی بین محیط‌ها باید remote مشترک (مثل S3، Azure Blob یا Hugging Face) پیکربندی و Credential آن به GitHub Secrets اضافه شود. **این کار انجام نشده و ادعایی هم درباره sync بین محیط‌ها نمی‌شود.**

# رفع اشکال (Troubleshooting)

## مشکلات رایج و راه‌حل‌ها

### ۱. `dvc repro` خطای `ModuleNotFoundError: No module named 'pandas'`

DVC از `python` مسیر PATH استفاده می‌کند، نه venv. ابتدا venv را فعال کنید:

```powershell
.\.venv\Scripts\Activate.ps1
dvc repro
```

یا مسیر venv را به PATH اضافه کنید:

```powershell
$env:PATH="$PWD\.venv\Scripts;$env:PATH"; dvc repro
```

### ۲. خطای `dvc.lock is git-ignored`

`dvc.lock` باید در Git commit شود (سوابق نسخه pipeline است). از `.gitignore` حذفش کنید.

### ۳. خروجی‌های to-ASCII در کنسول ویندوز

اگر با خطای `UnicodeEncodeError` (encoding cp1256) مواجه شدید:

```powershell
$env:PYTHONIOENCODING='utf-8'
```

### ۴. Docker Hub خطای 403 / RBAC access denied

در برخی شبکه‌ها (مثل ایران) Docker Hub مستقیم قابل دسترس نیست. راه‌حل محلی — pull از mirror و tag کردن:

```bash
docker pull docker.arvancloud.ir/library/python:3.12-slim
docker tag docker.arvancloud.ir/library/python:3.12-slim python:3.12-slim
docker build -t mlops-lifecycle-api .
```

**توجه:** `Dockerfile` استاندارد باقی مانده (`FROM python:3.12-slim`) و روی GitHub Runner (بدون تحریم) بدون مشکل کار می‌کند. این فقط راه‌حل شبکه محلی است.

### ۵. خطای `no remote specified` در dvc push

Remote در `.dvc/config.local` (محلی و غیر-committed) است. راه‌اندازی:

```bash
dvc remote add --local storage D:/dvc-storage/mlops-lifecycle
dvc remote default --local storage
```

### ۶. Champion پیدا نمی‌شود در API (`model_loaded: false`)

مدل champion در Git نیست (عمداً). آن را بسازید:

```bash
dvc repro
python -m src.registry.model_manager
```

### ۷. تست‌های evidently کند یا هشدار scipy

هشدارهای `DeprecationWarning` از کتابخانه‌های شخص ثالث (evidently/scipy) هستند و بی‌ضررند.

### ۸. پورت 8000 اشغال است

در `docker-compose.yml` پورت را تغییر دهید (مثلاً `"8001:8000"`).

## چه چیزهایی جایی که فکر می‌کنید نیستند؟

| مورد | کجاست؟ |
|---|---|
| دیتاست خام | `data/raw/` — در Git نیست، با DVC مدیریت می‌شود |
| مدل | `models/model.joblib` و `models/champion/` — در Git نیستند |
| گزارش drift | `reports/drift/` — خروجی اجرا، در Git نیست |
| نتیجه CT | `reports/ct/ct_result.json` — خروجی اجرا |
| متریک‌ها | `reports/metrics.json` — در Git هست (کوچک و ارزشمند) |

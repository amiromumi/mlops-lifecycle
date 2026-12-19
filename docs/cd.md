# CD — Continuous Delivery

> فایل: `.github/workflows/cd.yml`

## Trigger

- **Push تگ** با الگوی `v*.*.*` (مثلاً `v1.0.0`) — انتشار واقعی در GHCR
- `workflow_dispatch` — اجرای دستی (فقط `latest` و `sha-<commit>` منتشر می‌شود، بدون تگ نسخه)

## مراحل

1. Checkout + Python 3.12
2. `dvc repro` — بازتولید کامل pipeline (دیتاست از URL عمومی دریافت می‌شود؛ runner به remote محلی شما دسترسی ندارد)
3. `python -m src.registry.model_manager` — bootstrap مدل Champion (اگر موجود نباشد)
4. Build image با Docker Buildx
5. **Docker Smoke Test** — اجرای container و بررسی واقعی:
   - `GET /health` باید `model_loaded: true` برگرداند
   - `GET /model/info` باید اطلاعات نسخه داشته باشد
   - `POST /predict` با یک مشتری واقعی باید `probability` برگرداند
6. Push به **GHCR** (GitHub Container Registry) با tag های:
   - `latest`
   - `vX.Y.Z` (از git tag)
   - `sha-<commit>` (قابل ردیابی به commit)

## امنیت

- احراز هویت با `GITHUB_TOKEN` (بدون secret دستی) از طریق `docker/login-action`
- Permission دقیق: `contents: read` و `packages: write`
- هیچ secret داخل image قرار نمی‌گیرد (`.env` در `.dockerignore` است)

## Versioning

الگوی **Semantic Versioning** (`vMAJOR.MINOR.PATCH`):
- MAJOR: تغییر ناسازگار API یا معماری
- MINOR: قابلیت جدید (مثلاً مدل دوم، endpoint جدید)
- PATCH: رفع باگ

## سه مفهوم متمایز

| مفهوم | توضیح | وضعیت در این پروژه |
|---|---|---|
| **Image Publishing** | آپلود image به registry | ✓ پیاده‌سازی شده (GHCR) |
| **Container Execution** | اجرای container و تست آن | ✓ (smoke test در workflow + محلی) |
| **Production Deployment** | استقرار روی سرور واقعی production | ✗ سروری وجود ندارد |

**ادعای deploy روی production نمی‌شود.** برای افزودن deployment واقعی بعداً:

1. یک deployment target (Kubernetes cluster، VM، یا Cloud Run) اضافه کنید.
2. Credential آن را در GitHub Secrets ثبت کنید.
3. یک job جدید بعد از publish اضافه کنید که image را از GHCR pull و deploy کند (مثلاً با `kubectl set image` یا `docker service update`).

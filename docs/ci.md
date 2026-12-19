# CI — Continuous Integration

> فایل: `.github/workflows/ci.yml`

## Triggerها

- Pull Request به `main`
- Push به `main`
- اجرای دستی (`workflow_dispatch`)

## مراحل (همه در یک job)

1. **Checkout** — دریافت کد (`actions/checkout@v4`)
2. **Python 3.12** — با cache وابستگی‌ها (`actions/setup-python@v5` با `cache: pip`)
3. **نصب وابستگی‌ها** — از `requirements-dev.txt`
4. **Lint** — `ruff check .` (قوانین E/F/W/I/B/UP از `pyproject.toml`)
5. **اعتبارسنجی پیکربندی** — parse شدن `params.yaml` و `dvc.yaml` و وجود section های لازم
6. **اعتبارسنجی DVC** — `dvc dag` (ساختار pipeline سالم است)
7. **Unit Tests** — `tests/unit` (داده synthetic، بدون اینترنت)
8. **Integration Tests** — `tests/integration` (اجرای واقعی زنجیره validation → preprocessing → training → promotion روی داده synthetic)
9. **API Tests** — `tests/api` (FastAPI TestClient با مدل واقعی آموزش‌دیده در tmp)
10. **Smoke Import** — همه ماژول‌ها بدون خطا import می‌شوند

## اصول طراحی

- **سبک بودن:** CI روی هر PR مدل production آموزش نمی‌دهد؛ تست‌ها از fixture های قطعی (deterministic) استفاده می‌کنند و به دانلود دیتاست یا DVC remote نیاز ندارند.
- **امنیت:** `permissions: contents: read` (حداقل دسترسی ممکن).
- **Fail-fast:** شکست هر مرحله، کل workflow را ناموفق می‌کند و merge بلاک می‌شود.

## CI جایگزین Code Review نیست

| Automated Code Checks (CI) | Human Code Review |
|---|---|
| بررسی ماشینی: lint، تست، ساختار | قضاوت انسانی: طراحی، خوانایی، منطق business |
| سریع و عینی | کندتر اما CONTEXT دار |
| هر commit اجرا می‌شود | هر PR انجام می‌شود |
| خطاهای شناخته‌شده را می‌گیرد | راه‌حل‌های بهتر را پیشنهاد می‌دهد |

هر دو لازم هستند؛ CI پیش‌شرط merge است، نه جایگزین نظر انسانی.

## اجرای محلی معادل

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest tests
```

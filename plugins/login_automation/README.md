# Login Automation (Obscura) - How-to

Experimental plugin. Generates a reusable Obscura login script per target and keeps the browser session on the server.

## Setup
1. Install obscura: `bash skills/obscura/scripts/install.sh` (or set OBSCURA_BIN).
2. Restart Evonic, open the "Login Automation" nav item (/plugin/login-automation/).

## Usage
1. Click "Target baru", fill name, login URL, CSS selectors (username, password, submit).
2. Fill the success check: optional URL to open after login and a JS expression that is true when logged in.
3. Enter username and password, click "Simpan".
4. "Run (pakai sesi)": reuses the saved session; logs in again only if it expired.
5. "Login ulang": forces a fresh login. "Hapus sesi": wipes cookies. "Lihat script": the generated script.

## Security
- Credentials are Fernet-encrypted (key derived from SECRET_KEY, domain-separated); DB file mode 600.
- The API never returns credentials, only masked values. Blank fields on edit keep stored values.
- Scripts never contain credentials; they read LA_USERNAME/LA_PASSWORD from env at runtime.
- Run output is scrubbed of credentials before storage.
- Session/cookies: data/login_automation/profiles/<id>/ (mode 700), used as obscura --storage-dir.
- All API routes need a logged-in session; write routes also require same-origin.

## Rerun outside the UI
LA_USERNAME=... LA_PASSWORD=... LA_PROFILE=/path/profile bash login-<id>.sh
Exit 0 = LOGIN_OK, 2 = form not found, 3 = success check failed.

## Limits
Single-page form logins only (no captcha, MFA, or multi-step flows). Obscura not installed on this server yet, so live runs are untested.

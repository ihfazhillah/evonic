# Login Automation (Lightpanda / Obscura) - How-to

Experimental plugin. Generates a reusable Obscura login script per target and keeps the browser session on the server.

## Setup
1. Install lightpanda: `bash skills/lightpanda/scripts/install.sh` (resolved via LIGHTPANDA_BIN, skills/lightpanda/bin, ~/.local/bin, PATH). Obscura optional: `bash skills/obscura/scripts/install.sh`.
2. Restart Evonic, open the "Login Automation" nav item (/plugin/login-automation/).

## Usage
1. Click "Target baru", pick Engine (Lightpanda default), fill name, login URL, CSS selectors (username, password, submit).
2. Fill the success check: optional URL to open after login and a JS expression that is true when logged in.
3. Enter username and password, click "Simpan".
4. "Run (pakai sesi)": reuses the saved session; logs in again only if it expired.
5. "Login ulang": forces a fresh login. "Hapus sesi": wipes cookies. "Lihat script": the generated script.

## Security
- Credentials are Fernet-encrypted (key derived from SECRET_KEY, domain-separated); DB file mode 600.
- The API never returns credentials, only masked values. Blank fields on edit keep stored values.
- Scripts never contain credentials; they read LA_USERNAME/LA_PASSWORD from env at runtime.
- Run output is scrubbed of credentials before storage.
- Session/cookies: data/login_automation/profiles/<id>/ (mode 700). Lightpanda: cookies.json (mode 600) loaded with --cookie, saved with --cookie-jar. Obscura: --storage-dir.
- All API routes need a logged-in session; write routes also require same-origin.

## Rerun outside the UI
LA_USERNAME=... LA_PASSWORD=... LA_PROFILE=/path/profile [LA_FORCE=1] bash login-<id>.sh
Exit 0 = LOGIN_OK, 2 = form not found, 3 = success check failed.

## Limits
Single-page form logins only (no captcha, MFA, or multi-step flows). Lightpanda engine verified end to end on a local fixture (login, session reuse, wrong password exit 3, missing form exit 2). Lightpanda 1.0.x: login uses `lightpanda fetch --inject-script`; JS-heavy SPA logins may not render.

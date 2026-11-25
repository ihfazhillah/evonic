"""login_automation routes: UI page + JSON API (session auth + same-origin guard)."""
from __future__ import annotations
import os, shutil, subprocess, threading
from urllib.parse import urlparse
from flask import Blueprint, Response, jsonify, redirect, render_template, request, session
from .db import get_db, decrypt, profile_dir
from .script_gen import generate as gen_obscura
from .script_gen_lightpanda import generate as gen_lightpanda


def generate(r):
    return gen_lightpanda(r) if r["engine"] == "lightpanda" else gen_obscura(r)


def lightpanda_bin():
    c = [os.environ.get("LIGHTPANDA_BIN"), os.path.join(os.path.dirname(os.path.dirname(PLUGIN_DIR)), "skills", "lightpanda", "bin", "lightpanda"),
         os.path.expanduser("~/.local/bin/lightpanda"), shutil.which("lightpanda")]
    return next((x for x in c if x and os.path.isfile(x) and os.access(x, os.X_OK)), None)


def engine_bin(engine):
    return lightpanda_bin() if engine == "lightpanda" else shutil.which(os.environ.get("OBSCURA_BIN", "obscura"))

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
P = "/plugin/login-automation"


def _same_origin() -> bool:
    src = request.headers.get("Origin") or request.headers.get("Referer") or ""
    return bool(src) and urlparse(src).netloc == request.host


def _guard(fn):
    def w(*a, **k):
        if not session.get("authenticated"):
            return jsonify({"error": "unauthorized"}), 401
        if request.method not in ("GET", "HEAD") and not _same_origin():
            return jsonify({"error": "cross-origin request rejected"}), 403
        try:
            return fn(*a, **k)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
    w.__name__ = fn.__name__
    return w


def page():
    if not session.get("authenticated"):
        return redirect("/login")
    return render_template("login_automation/index.html")


@_guard
def targets():
    db = get_db()
    if request.method == "POST":
        return jsonify({"id": db.save(request.get_json(force=True) or {})}), 201
    return jsonify({"targets": db.list(), "obscura": bool(engine_bin("obscura")), "lightpanda": bool(lightpanda_bin())})


@_guard
def target(tid):
    db = get_db()
    if not db.raw(tid):
        return jsonify({"error": "not found"}), 404
    if request.method == "DELETE":
        db.delete(tid)
        shutil.rmtree(os.path.join(os.path.dirname(profile_dir(tid)), str(tid)), ignore_errors=True)
        return jsonify({"ok": True})
    if request.method == "PUT":
        db.save(request.get_json(force=True) or {}, tid)
    return jsonify({"target": db.public(db.raw(tid)), "runs": db.runs(tid)})


@_guard
def script(tid):
    r = get_db().raw(tid)
    if not r:
        return jsonify({"error": "not found"}), 404
    return Response(generate(r), mimetype="text/x-shellscript",
                    headers={"Content-Disposition": f"inline; filename=login-{tid}.sh"})


def _execute(tid, rid, force):
    db = get_db(); r = db.raw(tid)
    u, p = decrypt(r["username_enc"]), decrypt(r["password_enc"])
    if u is None or p is None:
        return db.finish_run(rid, tid, "error", "Cannot decrypt credentials (SECRET_KEY changed?). Re-enter them.")
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/tmp"),
           "LA_USERNAME": u, "LA_PASSWORD": p, "LA_PROFILE": profile_dir(tid), "LA_FORCE": "1" if force else "0"}
    if os.environ.get("OBSCURA_BIN"):
        env["OBSCURA_BIN"] = os.environ["OBSCURA_BIN"]
    if r["engine"] == "lightpanda":
        env["LIGHTPANDA_BIN"] = lightpanda_bin() or "lightpanda"
    try:
        cp = subprocess.run(["bash", "-c", generate(r)], env=env, capture_output=True, text=True, timeout=120)  # nosec: script is generated, creds via env
        out = (cp.stdout + cp.stderr)[-4000:]
        status = "reused" if "SESSION_REUSED" in out else ("ok" if cp.returncode == 0 else "failed")
    except subprocess.TimeoutExpired:
        out, status = "timeout after 120s", "failed"
    for secret in (u, p):  # defensive scrub: output must never contain plaintext credentials
        if secret:
            out = out.replace(secret, "***")
    db.finish_run(rid, tid, status, out)


@_guard
def run(tid):
    db = get_db()
    if not db.raw(tid):
        return jsonify({"error": "not found"}), 404
    eng = db.raw(tid)["engine"]
    if not engine_bin(eng):
        rid = db.start_run(tid)
        db.finish_run(rid, tid, "error", f"{eng} binary not installed. Run skills/{eng}/scripts/install.sh")
        return jsonify({"run_id": rid, "status": "error"}), 409
    force = bool((request.get_json(silent=True) or {}).get("force"))
    rid = db.start_run(tid)
    threading.Thread(target=_execute, args=(tid, rid, force), daemon=True).start()
    return jsonify({"run_id": rid, "status": "running"}), 202


@_guard
def clear_session(tid):
    d = profile_dir(tid)
    shutil.rmtree(d, ignore_errors=True); profile_dir(tid)
    return jsonify({"ok": True})


def create_blueprint() -> Blueprint:
    bp = Blueprint("login_automation", __name__, template_folder=os.path.join(PLUGIN_DIR, "templates"),
                   static_folder=os.path.join(PLUGIN_DIR, "static"), static_url_path=f"{P}/static")
    r = bp.add_url_rule
    r(f"{P}/", "page", page)
    r(f"{P}/api/targets", "targets", targets, methods=["GET", "POST"])
    r(f"{P}/api/targets/<int:tid>", "target", target, methods=["GET", "PUT", "DELETE"])
    r(f"{P}/api/targets/<int:tid>/script", "script", script)
    r(f"{P}/api/targets/<int:tid>/run", "run", run, methods=["POST"])
    r(f"{P}/api/targets/<int:tid>/session", "clear_session", clear_session, methods=["DELETE"])
    return bp

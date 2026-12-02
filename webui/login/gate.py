from http.cookies import SimpleCookie
from urllib.parse import parse_qs
import secrets

from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

CONFIG = {
    "cookie_name": "mydets_session",
    "cookie_seconds": 30 * 24 * 3600,
    "max_body_bytes": 1024
}

LOGIN_PAGE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MyDets</title>
<style>
body { font-family: system-ui, sans-serif; background: #f4f5f7; display: flex; align-items: center; justify-content: center; height: 100vh; margin: 0; }
form { background: #fff; padding: 32px; border-radius: 12px; box-shadow: 0 2px 12px rgba(0, 0, 0, .1); width: 340px; }
h1 { margin: 0 0 8px; font-size: 20px; }
p { margin: 0 0 16px; color: #555; font-size: 14px; }
input, button { width: 100%; box-sizing: border-box; padding: 10px; font-size: 15px; border-radius: 6px; }
input { border: 1px solid #bbb; margin-bottom: 12px; }
button { border: 0; background: #3f51b5; color: #fff; cursor: pointer; }
.error { color: #c62828; margin-bottom: 12px; font-size: 14px; }
</style>
</head>
<body>
<form method="post" action="/login">
<h1>MyDets</h1>
<p>Enter the password set when the server started.</p>
$error
<input type="password" name="password" autocomplete="off" autofocus required>
<button type="submit">Log in</button>
</form>
</body>
</html>
"""


class PasswordGate:
    """ASGI middleware that lets nothing through until the password set at the start of the server is entered on its login page."""

    def __init__(self, app: ASGIApp, password: str) -> None:
        """Initialize the gate, whose password and sessions live in memory until the server stops.

        Args:
            app: application to protect.
            password: password that opens a session.
        """
        self.app = app
        self.password = password
        self.sessions: set[str] = set()

    def session(self, scope: Scope) -> str | None:
        """Return the session of the cookie of a request, None when it has none that is open."""
        cookie = SimpleCookie(dict(scope["headers"]).get(b"cookie", b"").decode("latin-1"))
        morsel = cookie.get(CONFIG["cookie_name"])

        if morsel is None:
            return None

        return next((session for session in self.sessions if secrets.compare_digest(morsel.value, session)), None)

    @staticmethod
    def is_https(scope: Scope) -> bool:
        """Check whether the browser used https, directly or through the proxy of a platform."""
        forwarded = dict(scope["headers"]).get(b"x-forwarded-proto", b"").decode()
        return scope["scheme"] in ("https", "wss") or forwarded == "https"

    async def login(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Show the login page, and open a session when the password on it is right."""
        request = Request(scope, receive)
        error = ""

        if request.method == "POST" and request.headers.get("content-length", "0").isdigit() and int(request.headers["content-length"]) <= CONFIG["max_body_bytes"]:
            entered = parse_qs((await request.body()).decode()).get("password", [""])[0]

            if secrets.compare_digest(entered.encode(), self.password.encode()):
                session = secrets.token_urlsafe(32)
                self.sessions.add(session)
                response = RedirectResponse("/", status_code=303)

                # lax also sends the cookie when a link on another site opens the page
                response.set_cookie(CONFIG["cookie_name"], session, max_age=CONFIG["cookie_seconds"], httponly=True, samesite="lax", secure=self.is_https(scope))
                await response(scope, receive, send)
                return

            error = '<div class="error">Wrong password.</div>'

        response = HTMLResponse(LOGIN_PAGE.replace("$error", error), status_code=401 if error else 200)
        response.headers.update({"Cache-Control": "no-store", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"})
        await response(scope, receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        session = self.session(scope) if scope["type"] in ("http", "websocket") else None

        if scope["type"] == "lifespan" or (session and scope["path"] not in ("/login", "/logout")):
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008})
        elif session and scope["path"] == "/login":
            await RedirectResponse("/", status_code=303)(scope, receive, send)
        elif scope["path"] == "/login":
            await self.login(scope, receive, send)
        else:
            # logging out closes the session, and every other request goes to the login page
            self.sessions.discard(session)
            response: Response = RedirectResponse("/login", status_code=303)
            response.delete_cookie(CONFIG["cookie_name"])
            await response(scope, receive, send)

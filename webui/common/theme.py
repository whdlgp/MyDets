from nicegui import app, ui

CONFIG = {
    "fonts": "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap"
}

# every color of the web ui, in both modes
TOKENS = {
    "light": {
        "bg": "#F6F7F9",
        "surface": "#FFFFFF",
        "surface-2": "#F9FAFB",
        "border": "#E5E7EB",
        "border-strong": "#D1D5DB",
        "text": "#111827",
        "text-2": "#6B7280",
        "text-3": "#9CA3AF",
        "hover": "#F3F4F6",
        "accent": "#4F46E5",
        "accent-soft": "#EEF2FF",
        "ok": "#059669",
        "ok-soft": "#ECFDF5",
        "warn": "#D97706",
        "warn-soft": "#FFFBEB",
        "bad": "#DC2626",
        "bad-soft": "#FEF2F2",
        "grey-soft": "#F3F4F6",
        "console": "#0B0F17",
        "console-text": "#D1D5DB",
        "chart-2": "#F97316"
    },
    "dark": {
        "bg": "#0B0D12",
        "surface": "#12151C",
        "surface-2": "#171B23",
        "border": "#232834",
        "border-strong": "#323949",
        "text": "#E5E7EB",
        "text-2": "#9CA3AF",
        "text-3": "#6B7280",
        "hover": "#1A1F29",
        "accent": "#818CF8",
        "accent-soft": "#1E1B4B",
        "ok": "#34D399",
        "ok-soft": "#052E22",
        "warn": "#FBBF24",
        "warn-soft": "#2D1F04",
        "bad": "#F87171",
        "bad-soft": "#3B0D0D",
        "grey-soft": "#1F2430",
        "console": "#07090D",
        "console-text": "#D1D5DB",
        "chart-2": "#FB923C"
    }
}

STYLE = """
body { background: var(--bg); color: var(--text); font-family: Inter, system-ui, sans-serif; font-size: 14px; }
.nicegui-content { padding: 0; }
.mono { font-family: 'JetBrains Mono', Consolas, monospace; }
.muted { color: var(--text-2); }
.faint { color: var(--text-3); }

.sidebar { background: var(--surface) !important; border-right: 1px solid var(--border); }
.logo { width: 28px; height: 28px; border-radius: 8px; background: var(--accent); color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center; }
.nav-item { display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-radius: 8px; color: var(--text-2); font-weight: 500; text-decoration: none; }
.nav-item:hover { background: var(--hover); color: var(--text); }
.nav-item.active { background: var(--accent-soft); color: var(--accent); }
.nav-caption { font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--text-3); }

.page { width: 100%; max-width: 1200px; margin: 0 auto; padding: 32px 40px; gap: 24px; }
.page-title { font-size: 24px; font-weight: 700; letter-spacing: -.01em; }
.back-link { color: var(--text-2); text-decoration: none; font-size: 13px; }
.back-link:hover { color: var(--text); }

.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; box-shadow: 0 1px 2px rgba(16, 24, 40, .04); }
.card-head { padding: 14px 20px; border-bottom: 1px solid var(--border); }
.card-title { font-size: 15px; font-weight: 600; }
.card-caption { font-size: 12.5px; color: var(--text-2); }
.card-body { padding: 20px; }

.list-head { padding: 10px 20px; font-size: 12px; font-weight: 600; color: var(--text-2); border-bottom: 1px solid var(--border); }
.list-row { padding: 12px 20px; border-bottom: 1px solid var(--border); align-items: center; }
.list-row:last-child { border-bottom: none; }
.list-row.clickable { cursor: pointer; }
.list-row.clickable:hover { background: var(--hover); }

.pill { flex-wrap: nowrap; flex-shrink: 0; display: inline-flex; align-items: center; gap: 6px; height: 22px; padding: 0 9px; border-radius: 999px; font-size: 12px; font-weight: 600; white-space: nowrap; width: fit-content; }
.pill .dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
.tone-accent { background: var(--accent-soft); color: var(--accent); }
.tone-ok { background: var(--ok-soft); color: var(--ok); }
.tone-warn { background: var(--warn-soft); color: var(--warn); }
.tone-bad { background: var(--bad-soft); color: var(--bad); }
.tone-grey { background: var(--grey-soft); color: var(--text-2); }

.stat-label { font-size: 12px; font-weight: 500; color: var(--text-2); }
.stat-value { font-size: 24px; font-weight: 600; font-family: 'JetBrains Mono', Consolas, monospace; letter-spacing: -.02em; }
.stat-note { font-size: 12px; color: var(--text-2); }

.chip { height: 30px; padding: 0 12px; border-radius: 999px; border: 1px solid var(--border-strong); background: var(--surface); font-size: 13px; font-weight: 500; cursor: pointer; display: flex; align-items: center; gap: 6px; }
.chip.active { background: var(--text); border-color: var(--text); color: var(--bg); }

.console { background: var(--console); color: var(--console-text); border-radius: 10px; padding: 14px 16px; font-family: 'JetBrains Mono', Consolas, monospace; font-size: 12.5px; line-height: 1.6; white-space: pre; overflow: auto; display: flex; flex-direction: column-reverse; }
.code-view { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; font-family: 'JetBrains Mono', Consolas, monospace; font-size: 12.5px; white-space: pre; overflow: auto; }
.image-frame { border: 1px solid var(--border); border-radius: 10px; width: 100%; max-height: 520px; object-fit: contain; background: var(--surface-2); }
.image-empty { border: 1.5px dashed var(--border-strong); border-radius: 10px; height: 180px; color: var(--text-3); }
.banner { padding: 10px 14px; border-radius: 10px; font-size: 13px; }
.help { font-size: 12px; color: var(--text-2); }
.box { border: 1px solid var(--border); border-radius: 10px; background: var(--surface-2); padding: 12px 14px; }
.box-kind { font-size: 11px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--text-3); }

.q-btn { text-transform: none; border-radius: 8px; font-weight: 500; letter-spacing: 0; }
.q-btn__content { flex-wrap: nowrap; white-space: nowrap; }
.q-btn.btn-secondary.q-btn--outline:before { border: 1px solid var(--border-strong); }
.item-link { color: var(--text); text-decoration: none; }
.item-link:hover { color: var(--accent); }
.q-btn-toggle { border: 1px solid var(--border-strong); border-radius: 8px; background: var(--surface); padding: 2px; gap: 2px; }
.q-btn-toggle .q-btn { padding: 2px 12px; min-height: 30px; border-radius: 6px; }
.q-btn.bg-primary { color: #fff !important; }
.q-field--outlined .q-field__control { border-radius: 8px; background: var(--surface); }
.q-field--outlined .q-field__control:before { border-color: var(--border-strong); }
.q-field--disabled .q-field__control { background: var(--surface-2); }
.q-tabs { border-bottom: 1px solid var(--border); width: 100%; }
.q-tab { text-transform: none; font-weight: 500; min-height: 40px; padding: 0 14px; color: var(--text-2); }
.q-tab--active { color: var(--text); }
.q-tab__indicator { background: var(--accent); height: 2px; }
.q-tab__label { font-size: 14px; }
.q-tab-panels { background: transparent; }
.q-tab-panel { padding: 0; }
.q-linear-progress { border-radius: 4px; }
.q-linear-progress__track { background: var(--border) !important; opacity: 1 !important; }
.q-tooltip { font-size: 12.5px; background: var(--text); color: var(--bg); }
.q-menu, .q-dialog .q-card { background: var(--surface); color: var(--text); border-radius: 12px; }
.q-uploader { background: var(--surface); color: var(--text); border-radius: 10px; box-shadow: none; border: 1.5px dashed var(--border-strong); width: 100%; }
.q-uploader__header { background: transparent !important; color: var(--text-2) !important; }
.q-checkbox__label, .q-toggle__label { font-size: 14px; }
"""


def make_variables() -> str:
    """Write the tokens of both modes as css variables, quasar's brand colors included."""
    blocks = []

    for mode, colors in TOKENS.items():
        variables = "".join(f"--{key}: {value};" for key, value in colors.items())

        # quasar sets its brand colors inline on the body, so they need !important to change
        brand = f"--q-primary: {colors['accent']} !important; --q-secondary: {colors['text']} !important; --q-positive: {colors['ok']} !important; --q-negative: {colors['bad']} !important; --q-warning: {colors['warn']} !important;"
        blocks.append(f"body.body--{mode} {{ {variables} {brand} }}")

    return "\n".join(blocks)


def apply_defaults() -> None:
    """Give the quasar widgets the look of the web ui, once for the whole app."""
    ui.button.default_props("unelevated no-caps")
    ui.input.default_props("outlined dense")
    ui.number.default_props("outlined dense")
    ui.select.default_props("outlined dense options-dense")
    ui.tabs.default_props("no-caps dense align=left inline-label")
    ui.tab_panels.default_props("animated=false")
    ui.checkbox.default_props("dense")
    ui.switch.default_props("dense")
    ui.toggle.default_props("no-caps unelevated dense toggle-color=primary")


def add_theme() -> None:
    """Add the fonts, the style and the mode of this browser to the page."""
    ui.add_head_html(f'<link rel="stylesheet" href="{CONFIG["fonts"]}">')
    ui.add_head_html(f"<style>{make_variables()}\n{STYLE}</style>")
    ui.dark_mode(is_dark())


def is_dark() -> bool:
    """Tell whether this browser chose the dark mode."""
    return app.storage.user.get("dark", False)


def toggle_dark() -> None:
    """Switch this browser between the light and the dark mode."""
    app.storage.user["dark"] = not is_dark()
    ui.navigate.reload()


def color(key: str) -> str:
    """Return a token color of the current mode, for what css does not reach, such as the charts."""
    return TOKENS["dark" if is_dark() else "light"][key]

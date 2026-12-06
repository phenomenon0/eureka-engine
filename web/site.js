// Eureka Engine v2 — Shared Site Controller
// Unified theme (eureka-theme), OS switcher, clipboard copy, ARIA tabs with keyboard nav.
// Zero unsolicited localhost fetches on static page load (0 offline console errors).

(function () {
  const THEME_KEY = "eureka-theme";
  const VALID_OS = ["mac", "linux", "windows", "other"];

  function getTheme() {
    const attr = document.documentElement.getAttribute("data-theme");
    return attr === "dark" ? "dark" : "light";
  }

  function syncThemeControls(theme) {
    const isDark = theme === "dark";
    const nextLabel = isDark ? "Light" : "Dark";
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.textContent = nextLabel;
      btn.setAttribute("aria-pressed", String(isDark));
      btn.setAttribute("aria-label", isDark ? "Switch to light paper theme" : "Switch to dark obsidian theme");
    });
  }

  function setTheme(theme, persist) {
    const next = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    if (persist !== false) {
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch (_) {}
    }
    syncThemeControls(next);
    window.dispatchEvent(new CustomEvent("eureka:theme", { detail: { theme: next } }));
    return next;
  }

  function initTheme() {
    let saved = null;
    try {
      saved = localStorage.getItem(THEME_KEY);
    } catch (_) {}
    const current = document.documentElement.getAttribute("data-theme");
    const initial =
      saved === "dark" || saved === "light"
        ? saved
        : current === "dark"
          ? "dark"
          : "light";
    setTheme(initial, false);

    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setTheme(getTheme() === "dark" ? "light" : "dark", true);
      });
    });
  }

  function detectOs() {
    const param = new URLSearchParams(window.location.search).get("os");
    if (param && VALID_OS.includes(param)) return param;
    const ua = navigator.userAgent || "";
    if (/Windows/i.test(ua)) return "windows";
    if (/Macintosh/i.test(ua) && navigator.maxTouchPoints < 2) return "mac";
    if (/Linux/i.test(ua) && !/Android/i.test(ua)) return "linux";
    return "linux";
  }

  function setOs(os) {
    const next = VALID_OS.includes(os) ? os : "linux";
    document.documentElement.dataset.os = next;
    document.querySelectorAll("[data-set-os]").forEach((btn) => {
      const active = btn.dataset.setOs === next;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    return next;
  }

  function initOsSwitcher() {
    const initial = VALID_OS.includes(document.documentElement.dataset.os) &&
      document.documentElement.dataset.os !== "other"
      ? document.documentElement.dataset.os
      : detectOs();
    setOs(initial);

    document.querySelectorAll("[data-set-os]").forEach((btn) => {
      btn.addEventListener("click", () => setOs(btn.dataset.setOs));
    });
  }

  async function copyText(text) {
    if (!text) return false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (_) {}
    }
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch (_) {
      return false;
    }
  }

  function initCopyButtons() {
    document.querySelectorAll("[data-copy], [data-copy-target]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        let text = btn.dataset.copy || "";
        if (!text && btn.dataset.copyTarget) {
          const target = document.getElementById(btn.dataset.copyTarget);
          if (target) text = target.textContent.trim();
        }
        const ok = await copyText(text);
        if (!ok) return;
        const orig = btn.dataset.origLabel || btn.textContent;
        btn.dataset.origLabel = orig;
        btn.textContent = "Copied";
        window.clearTimeout(btn._copyTimer);
        btn._copyTimer = window.setTimeout(() => {
          btn.textContent = orig;
        }, 1400);
      });
    });
  }

  function activateTab(group, btn) {
    const buttons = Array.from(group.querySelectorAll("[data-tab-btn]"));
    const panes = Array.from(group.querySelectorAll("[data-tab-pane]"));
    const target = btn.dataset.tabBtn;
    buttons.forEach((b) => {
      const isSelected = b === btn;
      b.classList.toggle("active", isSelected);
      b.setAttribute("aria-selected", String(isSelected));
      b.setAttribute("tabindex", isSelected ? "0" : "-1");
    });
    panes.forEach((p) => {
      const match = p.dataset.tabPane === target;
      p.classList.toggle("active", match);
      if (match) p.removeAttribute("hidden");
      else p.setAttribute("hidden", "");
    });
  }

  function initTabGroups() {
    document.querySelectorAll("[data-tab-group]").forEach((group) => {
      const buttons = Array.from(group.querySelectorAll("[data-tab-btn]"));
      if (!buttons.length) return;
      const initial = buttons.find((b) => b.classList.contains("active") || b.getAttribute("aria-selected") === "true") || buttons[0];
      activateTab(group, initial);

      buttons.forEach((btn, idx) => {
        btn.addEventListener("click", () => activateTab(group, btn));
        btn.addEventListener("keydown", (e) => {
          let nextIdx = -1;
          if (e.key === "ArrowRight") nextIdx = (idx + 1) % buttons.length;
          else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + buttons.length) % buttons.length;
          else if (e.key === "Home") nextIdx = 0;
          else if (e.key === "End") nextIdx = buttons.length - 1;
          if (nextIdx >= 0) {
            e.preventDefault();
            activateTab(group, buttons[nextIdx]);
            buttons[nextIdx].focus();
          }
        });
      });
    });
  }

  window.EurekaSite = {
    setTheme,
    getTheme,
    copyText,
    setOs,
  };

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initOsSwitcher();
    initCopyButtons();
    initTabGroups();
  });
})();

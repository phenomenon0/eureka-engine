// Eureka Engine Site Controller — OS switcher, theme toggle, clipboard copy,
// interactive code tabs, i18n-aware dynamic labels, and live daemon detection (:9932).

(function () {
  function tr(key, fallback) {
    if (window.EurekaI18n && typeof window.EurekaI18n.t === "function") {
      const v = window.EurekaI18n.t(key);
      if (v !== null) return v;
    }
    return fallback;
  }

  function updateThemeLabels() {
    const theme = document.documentElement.getAttribute("data-theme") || "light";
    const label = theme === "dark" ? tr("nav.light", "Light") : tr("nav.dark", "Dark");
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.textContent = label;
    });
  }

  function setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem("eureka-site-theme", theme); } catch (_) {}
    updateThemeLabels();
  }

  function initTheme() {
    let saved = null;
    try { saved = localStorage.getItem("eureka-site-theme"); } catch (_) {}
    const initial =
      saved === "dark" || saved === "light"
        ? saved
        : window.matchMedia("(prefers-color-scheme: dark)").matches
          ? "dark"
          : "light";
    setTheme(initial);
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme");
        setTheme(cur === "dark" ? "light" : "dark");
      });
    });
  }

  function setOs(os) {
    const valid = ["mac", "windows", "linux", "other"];
    const next = valid.includes(os) ? os : "other";
    document.documentElement.dataset.os = next;
    document.querySelectorAll("[data-set-os]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.setOs === next);
    });
  }

  function initOsSwitcher() {
    const cur = document.documentElement.dataset.os || "linux";
    setOs(cur);
    document.querySelectorAll("[data-set-os]").forEach((btn) => {
      btn.addEventListener("click", () => setOs(btn.dataset.setOs));
    });
  }

  function initCopyButtons() {
    document.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const text = btn.dataset.copy;
        try {
          await navigator.clipboard.writeText(text);
          const orig = btn.textContent;
          btn.textContent = tr("hero.copied", "Copied");
          setTimeout(() => {
            const key = btn.dataset.i18n;
            btn.textContent = key ? tr(key, orig) : orig;
          }, 1400);
        } catch (_) {}
      });
    });
  }

  function initCodeTabs() {
    document.querySelectorAll("[data-tab-group]").forEach((group) => {
      const buttons = group.querySelectorAll("[data-tab-btn]");
      const panes = group.querySelectorAll("[data-tab-pane]");
      buttons.forEach((btn) => {
        btn.addEventListener("click", () => {
          const target = btn.dataset.tabBtn;
          buttons.forEach((b) => b.classList.toggle("active", b === btn));
          panes.forEach((p) => p.classList.toggle("active", p.dataset.tabPane === target));
        });
      });
    });
  }

  let daemonConnected = false;
  let daemonBackend = "";
  function renderDaemonPill() {
    const badge = document.getElementById("local-daemon-pill");
    if (!badge) return;
    if (daemonConnected) {
      const label = tr("nav.connected", "Connected · :9932");
      badge.innerHTML = `<span class="dot online"></span>${daemonBackend ? `${label} (${daemonBackend})` : label}`;
      badge.href = "./app/?endpoint=" + encodeURIComponent("http://127.0.0.1:9932");
      badge.title = "Open Eureka App paired to your local eureka serve (:9932) daemon";
    } else {
      badge.innerHTML = `<span class="dot"></span>${tr("nav.connect", "Connect Eureka")}`;
      badge.href = "./app/";
    }
  }

  async function probeLocalDaemon() {
    const badge = document.getElementById("local-daemon-pill");
    if (!badge) return;
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 900);
      const res = await fetch("http://127.0.0.1:9932/health", { signal: ctrl.signal });
      clearTimeout(timer);
      if (res.ok) {
        const j = await res.json().catch(() => null);
        daemonConnected = true;
        daemonBackend = j && j.backend ? String(j.backend).toUpperCase() : "";
        renderDaemonPill();
      }
    } catch (_) {}
  }

  document.addEventListener("eureka:langchange", () => {
    updateThemeLabels();
    renderDaemonPill();
  });

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initOsSwitcher();
    initCopyButtons();
    initCodeTabs();
    probeLocalDaemon();
  });
})();

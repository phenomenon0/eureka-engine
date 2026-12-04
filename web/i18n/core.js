// Eureka Engine Internationalization Runtime (14 locales, auto-detect, ?lang= deep links, RTL).
// Priority: 1) ?lang=<code> URL param (for press/publication links)
//           2) localStorage("eureka-site-lang") saved user preference
//           3) navigator.languages / navigator.language auto-detection
//           4) fallback "en"

(function () {
  const SUPPORTED = [
    { code: "en",    label: "English",    short: "EN",    dir: "ltr" },
    { code: "ja",    label: "日本語",      short: "JA",    dir: "ltr" },
    { code: "ru",    label: "Русский",    short: "RU",    dir: "ltr" },
    { code: "zh-CN", label: "简体中文",    short: "简中",   dir: "ltr" },
    { code: "zh-TW", label: "繁體中文",    short: "繁中",   dir: "ltr" },
    { code: "ko",    label: "한국어",      short: "KO",    dir: "ltr" },
    { code: "de",    label: "Deutsch",    short: "DE",    dir: "ltr" },
    { code: "fr",    label: "Français",   short: "FR",    dir: "ltr" },
    { code: "es",    label: "Español",    short: "ES",    dir: "ltr" },
    { code: "pt-BR", label: "Português",  short: "PT",    dir: "ltr" },
    { code: "it",    label: "Italiano",   short: "IT",    dir: "ltr" },
    { code: "pl",    label: "Polski",     short: "PL",    dir: "ltr" },
    { code: "tr",    label: "Türkçe",     short: "TR",    dir: "ltr" },
    { code: "ar",    label: "العربية",    short: "AR",    dir: "rtl" },
    { code: "sw",    label: "Kiswahili",  short: "SW",    dir: "ltr" },
    { code: "zu",    label: "isiZulu",    short: "ZU",    dir: "ltr" },
  ];

  const STORE = (window.EUREKA_LOCALES = window.EUREKA_LOCALES || {});

  function normalizeLang(raw) {
    if (!raw) return null;
    const s = String(raw).trim().replace(/_/g, "-").toLowerCase();
    if (!s) return null;
    const exact = SUPPORTED.find((l) => l.code.toLowerCase() === s);
    if (exact) return exact.code;
    if (s.startsWith("zh")) {
      if (s.includes("tw") || s.includes("hk") || s.includes("mo") || s.includes("hant")) {
        return "zh-TW";
      }
      return "zh-CN";
    }
    if (s.startsWith("pt")) return "pt-BR";
    if (s.startsWith("ja")) return "ja";
    if (s.startsWith("ru") || s.startsWith("be") || s.startsWith("kk")) return "ru";
    if (s.startsWith("ko")) return "ko";
    if (s.startsWith("de")) return "de";
    if (s.startsWith("fr")) return "fr";
    if (s.startsWith("es")) return "es";
    if (s.startsWith("it")) return "it";
    if (s.startsWith("pl")) return "pl";
    if (s.startsWith("tr")) return "tr";
    if (s.startsWith("ar")) return "ar";
    if (s.startsWith("sw")) return "sw";
    if (s.startsWith("zu")) return "zu";
    if (s.startsWith("en")) return "en";
    return null;
  }

  function detectLang() {
    const param = new URLSearchParams(location.search).get("lang");
    const fromParam = normalizeLang(param);
    if (fromParam) return fromParam;

    try {
      const saved = normalizeLang(localStorage.getItem("eureka-site-lang"));
      if (saved) return saved;
    } catch (_) {}

    const prefs = Array.isArray(navigator.languages) && navigator.languages.length
      ? navigator.languages
      : [navigator.language || "en"];
    for (const p of prefs) {
      const hit = normalizeLang(p);
      if (hit) return hit;
    }
    return "en";
  }

  function getDict(code) {
    return STORE[code] || STORE.en || {};
  }

  function t(key, code) {
    const lang = code || document.documentElement.dataset.lang || "en";
    const dict = getDict(lang);
    if (Object.prototype.hasOwnProperty.call(dict, key)) return dict[key];
    const en = getDict("en");
    if (Object.prototype.hasOwnProperty.call(en, key)) return en[key];
    return null;
  }

  function applyLang(code, options) {
    const opts = options || {};
    const norm = normalizeLang(code) || "en";
    const meta = SUPPORTED.find((l) => l.code === norm) || SUPPORTED[0];

    document.documentElement.lang = meta.code;
    document.documentElement.dir = meta.dir;
    document.documentElement.dataset.lang = meta.code;

    if (opts.persist) {
      try { localStorage.setItem("eureka-site-lang", meta.code); } catch (_) {}
    }
    if (opts.updateUrl) {
      const u = new URL(location.href);
      if (meta.code === "en") u.searchParams.delete("lang");
      else u.searchParams.set("lang", meta.code);
      history.replaceState(null, "", u.pathname + u.search + u.hash);
    }

    // Update page title & meta description if keyed
    const pageKey = document.body && document.body.dataset.page;
    if (pageKey) {
      const titleVal = t(`meta.${pageKey}.title`, meta.code);
      if (titleVal) document.title = titleVal;
      const descVal = t(`meta.${pageKey}.desc`, meta.code);
      const descEl = document.querySelector('meta[name="description"]');
      if (descVal && descEl) descEl.setAttribute("content", descVal);
    }

    // Translate plain text nodes
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const val = t(el.dataset.i18n, meta.code);
      if (val !== null) el.textContent = val;
    });

    // Translate rich inline HTML nodes (used only for controlled <strong>/<code>/<br/> markup)
    document.querySelectorAll("[data-i18n-html]").forEach((el) => {
      const val = t(el.dataset.i18nHtml, meta.code);
      if (val !== null) el.innerHTML = val;
    });

    // Translate placeholders
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const val = t(el.dataset.i18nPlaceholder, meta.code);
      if (val !== null) el.setAttribute("placeholder", val);
    });

    // Update active selector value
    document.querySelectorAll("[data-lang-select]").forEach((sel) => {
      sel.value = meta.code;
    });

    // Propagate ?lang= to internal .html links so press visitors stay in their language
    document.querySelectorAll('a[href^="./"]').forEach((a) => {
      const raw = a.dataset.origHref || a.getAttribute("href");
      if (!a.dataset.origHref) a.dataset.origHref = raw;
      if (!/\.html($|#|\?)/.test(raw)) return;
      const [pathPart, hashPart] = raw.split("#");
      const url = new URL(pathPart, "https://eureka.local/");
      if (meta.code === "en") url.searchParams.delete("lang");
      else url.searchParams.set("lang", meta.code);
      const next = "." + url.pathname + url.search + (hashPart ? "#" + hashPart : "");
      a.setAttribute("href", next);
    });

    document.dispatchEvent(new CustomEvent("eureka:langchange", { detail: { lang: meta.code, dir: meta.dir } }));
  }

  function mountSwitcher() {
    document.querySelectorAll("[data-lang-slot]").forEach((slot) => {
      if (slot.dataset.mounted) return;
      slot.dataset.mounted = "1";
      const wrap = document.createElement("label");
      wrap.className = "lang-picker";
      wrap.setAttribute("aria-label", "Language");

      const sel = document.createElement("select");
      sel.setAttribute("data-lang-select", "");
      sel.setAttribute("aria-label", "Select language");
      for (const l of SUPPORTED) {
        const opt = document.createElement("option");
        opt.value = l.code;
        opt.textContent = `${l.label}`;
        sel.appendChild(opt);
      }
      sel.addEventListener("change", () => {
        applyLang(sel.value, { persist: true, updateUrl: true });
      });
      wrap.appendChild(sel);
      slot.appendChild(wrap);
    });
  }

  window.EurekaI18n = {
    SUPPORTED,
    detectLang,
    applyLang,
    t,
  };

  document.addEventListener("DOMContentLoaded", () => {
    mountSwitcher();
    const initial = detectLang();
    applyLang(initial, { persist: false, updateUrl: false });
  });
})();

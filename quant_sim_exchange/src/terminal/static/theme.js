(() => {
  const key = "simex-theme";
  const themes = ["system", "dark", "light"];
  const system = matchMedia("(prefers-color-scheme: dark)");
  let theme = "dark";
  let revision = 0;
  let writes = Promise.resolve();
  try { theme = localStorage.getItem(key) || theme; } catch { /* Storage may be disabled. */ }

  function apply() {
    const resolved = theme === "system" ? (system.matches ? "dark" : "light") : theme;
    document.documentElement.dataset.theme = resolved;
    const picker = document.getElementById("simexTheme");
    if (picker) picker.value = theme;
    window.dispatchEvent(new Event("simex-theme"));
  }

  system.addEventListener("change", () => { if (theme === "system") apply(); });
  window.addEventListener("storage", event => {
    if (event.key === key && themes.includes(event.newValue)) {
      theme = event.newValue;
      revision++;
      apply();
    }
  });
  document.addEventListener("DOMContentLoaded", () => {
    apply();
    document.getElementById("simexTheme")?.addEventListener("change", event => {
      const selected = event.target.value;
      theme = selected;
      revision++;
      try { localStorage.setItem(key, theme); } catch { /* Use the server preference. */ }
      apply();
      writes = writes.then(() => fetch("/api/preferences/theme", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(selected),
      })).catch(() => {});
    });

    const before = revision;
    fetch("/api/preferences/theme").then(response => response.json()).then(data => {
      if (revision === before && themes.includes(data.theme)) {
        theme = data.theme;
        apply();
      }
    }).catch(() => {});
  });
  apply();
})();

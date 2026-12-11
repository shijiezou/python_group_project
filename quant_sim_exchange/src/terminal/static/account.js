(() => {
  const style = document.createElement("style");
  style.textContent = ".account-menu{display:flex;align-items:center;gap:10px;font-size:12px;white-space:nowrap}.account-menu button{font:inherit;color:var(--muted);border:0;background:none;cursor:pointer;padding:4px}.account-menu a{color:var(--accent);text-decoration:none}";
  document.head.append(style);
  document.addEventListener("DOMContentLoaded", async () => {
    const container = document.querySelector(".top-tools") || document.querySelector(".header-inner") || document.querySelector(".topbar-inner") || document.querySelector(".brand-cluster");
    if (!container) return;
    const menu = document.createElement("div"); menu.className = "account-menu";
    container.append(menu);
    const result = await fetch("/api/auth/me");
    if (!result.ok) {
      const login = document.createElement("a"); login.href = "/login"; login.textContent = "登录 / 注册"; menu.append(login); return;
    }
    const data = await result.json();
    const name = document.createElement("span"); name.textContent = data.user.username;
    const logout = document.createElement("button"); logout.type = "button"; logout.textContent = "退出";
    logout.addEventListener("click", async () => {
      logout.disabled = true;
      const response = await fetch("/api/auth/logout", { method: "POST" });
      if (response.ok) location.assign("/login");
      else { logout.disabled = false; logout.textContent = "退出失败，重试"; }
    });
    menu.append(name, logout);
  });
  const originalFetch = window.fetch;
  window.fetch = async (...args) => {
    const response = await originalFetch(...args);
    const path = typeof args[0] === "string" ? args[0] : args[0].url;
    if (response.status === 401 && path.startsWith("/api/") && path !== "/api/auth/me" && location.pathname !== "/") {
      location.replace(`/login?next=${encodeURIComponent(location.pathname)}`);
    }
    return response;
  };
})();

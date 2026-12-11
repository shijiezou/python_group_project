"use strict";
let registerMode = false;
const field = id => document.getElementById(id);
function selectMode(register) {
  registerMode = register;
  field("authTitle").textContent = register ? "创建账号" : "登录账号";
  field("authSubmit").textContent = register ? "注册并登录" : "登录";
  field("confirmationLabel").hidden = !register;
  field("confirmation").required = register;
  field("password").autocomplete = register ? "new-password" : "current-password";
  field("loginTab").setAttribute("aria-selected", String(!register));
  field("registerTab").setAttribute("aria-selected", String(register));
  field("authError").textContent = "";
}
field("loginTab").addEventListener("click", () => selectMode(false));
field("registerTab").addEventListener("click", () => selectMode(true));
field("authForm").addEventListener("submit", async event => {
  event.preventDefault();
  if (registerMode && field("password").value !== field("confirmation").value) {
    field("authError").textContent = "两次密码不一致"; return;
  }
  const controls = [...document.querySelectorAll("button,input")];
  controls.forEach(control => control.disabled = true);
  try {
    const response = await fetch(`/api/auth/${registerMode ? "register" : "login"}`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: field("username").value, password: field("password").value }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "请检查用户名和密码格式");
    const next = new URLSearchParams(location.search).get("next");
    let destination = ["/", "/terminal", "/terminal#backtest", "/journal", "/game"].includes(next) ? next : "/terminal";
    if (destination === "/terminal" && location.hash === "#backtest") destination += "#backtest";
    location.replace(destination);
  } catch (error) { field("authError").textContent = error.message; }
  finally { controls.forEach(control => control.disabled = false); }
});

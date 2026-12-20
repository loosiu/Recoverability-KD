"use strict";

async function copyText(button) {
  const target = document.getElementById(button.dataset.copy);
  if (!target) return;
  const text = target.textContent;
  const original = button.textContent;
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
    } else {
      const area = document.createElement("textarea");
      area.value = text;
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      const copied = document.execCommand("copy");
      area.remove();
      if (!copied) throw new Error("Clipboard unavailable");
    }
    button.textContent = "Copied!";
    document.getElementById("copy-status").textContent = "Copied to clipboard.";
  } catch (_) {
    button.textContent = "Select text to copy";
    document.getElementById("copy-status").textContent = "Clipboard unavailable. Please select the text to copy.";
  }
  window.setTimeout(() => { button.textContent = original; }, 2200);
}
document.querySelectorAll("[data-copy]").forEach(button => {
  button.addEventListener("click", () => copyText(button));
});

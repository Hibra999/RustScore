function followLegacyReference() {
  const link = document.getElementById(location.hash.slice(1));
  if (link?.classList.contains("reference-redirect")) location.replace(link.href);
}

followLegacyReference();
window.addEventListener("hashchange", followLegacyReference);

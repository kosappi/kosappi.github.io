// Selecting a building opens its details. Without JavaScript every panel stays open.
(function () {
  const panels = Array.from(document.querySelectorAll(".panel"));
  const openers = Array.from(document.querySelectorAll("[data-open]"));
  const command = function (name) {
    return document.querySelector('.command[data-open="' + name + '"]');
  };

  document.documentElement.classList.add("js");

  // Shows one panel, or none when name is null
  function select(name) {
    panels.forEach(function (panel) {
      panel.hidden = panel.id !== name;
    });
    openers.forEach(function (opener) {
      const on = opener.dataset.open === name;
      opener.classList.toggle("selected", on);
      if (opener.hasAttribute("aria-expanded")) opener.setAttribute("aria-expanded", String(on));
    });
    document.querySelectorAll(".minimap i").forEach(function (dot) {
      dot.classList.toggle("selected", dot.classList.contains(name));
    });
  }

  function open(name) {
    const panel = document.getElementById(name);
    select(name);
    panel.focus({ preventScroll: true });
    // On small screens the panel is below the map
    const box = panel.getBoundingClientRect();
    if (box.top < 0 || box.top > window.innerHeight - 160) panel.scrollIntoView({ block: "start" });
  }

  function close(name) {
    select(null);
    command(name).focus({ preventScroll: true });
  }

  openers.forEach(function (opener) {
    opener.addEventListener("click", function () {
      const name = opener.dataset.open;
      if (document.getElementById(name).hidden) open(name);
      else close(name);
    });
  });

  panels.forEach(function (panel) {
    const button = panel.querySelector(".close");
    button.hidden = false;
    button.addEventListener("click", function () {
      close(panel.id);
    });
  });

  document.addEventListener("keydown", function (event) {
    const shown = panels.find(function (panel) {
      return !panel.hidden;
    });
    if (event.key === "Escape" && shown) close(shown.id);
  });

  select("works");

  // Switches the design and remembers it for the next visit
  const themes = Array.from(document.querySelectorAll("[data-set-theme]"));

  function showTheme(name) {
    document.documentElement.dataset.theme = name;
    themes.forEach(function (button) {
      button.setAttribute("aria-pressed", String(button.dataset.setTheme === name));
    });
  }

  themes.forEach(function (button) {
    button.addEventListener("click", function () {
      showTheme(button.dataset.setTheme);
      try {
        localStorage.setItem("theme", button.dataset.setTheme);
      } catch (e) { /* storage is blocked: the choice lasts for this visit */ }
    });
  });

  showTheme(document.documentElement.dataset.theme || "tusk");
  document.querySelector(".themes").hidden = false;

  // Hit Me! takes some health, which then comes back
  const health = document.querySelector(".health i");
  let hp = 100;
  let healing = null;

  function showHealth() {
    health.style.setProperty("--hp", hp + "%");
    health.style.setProperty("--hp-color", hp > 60 ? "#28c828" : hp > 30 ? "#f0d020" : "#e03020");
  }

  document.querySelector(".hit").addEventListener("click", function () {
    hp = Math.max(hp - 12, 4);
    showHealth();
    clearInterval(healing);
    healing = setInterval(function () {
      hp = Math.min(hp + 4, 100);
      showHealth();
      if (hp === 100) clearInterval(healing);
    }, 700);
  });
})();

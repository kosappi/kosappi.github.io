// drag window //

// Scrolls the page while dragging near its edge. The page hides its scroll bars,
// so this is how a window that sticks out of the screen is reached.
function scrollNearEdge(event) {
  const edge = 20;
  const step = function (position, size) {
    if (position < edge) return -edge;
    if (size - position < edge) return edge;
    return 0;
  };
  const root = document.documentElement;
  window.scrollBy(step(event.clientX, root.clientWidth), step(event.clientY, root.clientHeight));
}

// Makes a window draggable with the left mouse button.
// Without a handle, the whole window except its buttons can be grabbed.
function makeDraggable(win, handleSelector) {
  let drag = null;
  let suppressClickOn = null;

  win.addEventListener("mousedown", function (event) {
    if (event.button !== 0 || event.target.closest("button")) return;
    if (handleSelector && !event.target.closest(handleSelector)) return;

    const active = document.activeElement;
    if (active && active !== document.body && !active.contains(event.target)) active.blur();

    // Prevents native dragging of images and links
    event.preventDefault();
    suppressClickOn = null;
    drag = { target: event.target, x: event.pageX, y: event.pageY, moved: false };
    document.addEventListener("mousemove", onMove);
    document.addEventListener("mouseup", onEnd);
  });

  // A drag that starts and ends on the same link must not open it
  win.addEventListener("click", function (event) {
    if (event.target === suppressClickOn) event.preventDefault();
    suppressClickOn = null;
  });

  function onMove(event) {
    // The button was released outside the page
    if (event.buttons === 0) {
      onEnd(event);
      return;
    }

    const dx = event.pageX - drag.x;
    const dy = event.pageY - drag.y;
    if (!drag.moved) {
      if (dx === 0 && dy === 0) return;
      const style = getComputedStyle(win);
      drag.left = parseFloat(style.left) || 0;
      drag.top = parseFloat(style.top) || 0;
      drag.moved = true;
    }
    win.style.left = drag.left + dx + "px";
    win.style.top = drag.top + dy + "px";
    scrollNearEdge(event);
    event.preventDefault();
  }

  function onEnd(event) {
    document.removeEventListener("mousemove", onMove);
    document.removeEventListener("mouseup", onEnd);
    if (drag.moved && event.target === drag.target) suppressClickOn = event.target;
    drag = null;
  }
}

makeDraggable(document.querySelector(".main-window"), "div.title");
document.querySelectorAll(".nxtwdw").forEach(function (win) {
  makeDraggable(win);
});

let topZIndex = 2;

function bringToFront(win) {
  topZIndex += 1;
  win.style.zIndex = topZIndex;
}

// open window //

function openWindow(win) {
  win.classList.remove("close_window");
  bringToFront(win);
  win.focus({ preventScroll: true });
  // On small screens the window opens below the main one, so bring it into view
  win.scrollIntoView({ block: "nearest" });
}

// close window //

function closeWindow(win, opener) {
  win.classList.add("close_window");
  // Return focus to the menu item, or to the page link if the menu is closed too
  const openerVisible = opener && opener.getClientRects().length > 0;
  (openerVisible ? opener : document.querySelector(".lite-link")).focus();
}

document.querySelector(".main-window .close-box").addEventListener("click", function () {
  closeWindow(document.querySelector(".main-window"));
});

["works", "education", "research"].forEach(function (name) {
  const win = document.querySelector("." + name + "-window");
  const opener = document.querySelector("." + name + "-open");

  opener.addEventListener("click", function () {
    openWindow(win);
  });
  win.querySelector(".close-box").addEventListener("click", function () {
    closeWindow(win, opener);
  });
  win.addEventListener("keydown", function (event) {
    if (event.key === "Escape") closeWindow(win, opener);
  });
});

// Keep the keyboard focus from being hidden behind another window
document.querySelectorAll(".content").forEach(function (win) {
  win.addEventListener("focusin", function (event) {
    if (event.target.matches(":focus-visible")) bringToFront(win);
  });
});

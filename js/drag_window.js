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

// open window //

["works", "education", "research"].forEach(function (name) {
  document.querySelector("." + name + "-open").addEventListener("click", function () {
    document.querySelector("." + name + "-window").classList.remove("close_window");
  });
});

// close window //

document.querySelectorAll(".close-box").forEach(function (box) {
  box.addEventListener("click", function () {
    box.closest(".content").classList.add("close_window");
  });
});

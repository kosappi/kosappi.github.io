$(function () {
  $("#content").draggable({
    handle: "div.title"

  });
});
$(function () {
  $(".nxtwdw").draggable();
});

var topZIndex = 2;

function bringToFront($window) {
  topZIndex += 1;
  $window.css("z-index", topZIndex);
}

// open window //

function openWindow($window) {
  $window.removeClass("close_window");
  bringToFront($window);
  $window[0].focus({ preventScroll: true });
  // On small screens the window opens below the main one, so bring it into view
  $window[0].scrollIntoView({ block: "nearest" });
}

// close window //

function closeWindow($window, $opener) {
  $window.addClass("close_window");
  // Return focus to the menu item, or to the page link if the menu is closed too
  ($opener.is(":visible") ? $opener : $(".lite-link")).trigger("focus");
}

$(function () {
  $(".close-active-1").click(function () {
    closeWindow($(".main-window"), $());
  });

  $.each({ works: 2, education: 3, research: 4 }, function (name, number) {
    var $window = $("." + name + "-window");
    var $opener = $("." + name + "-open");

    $opener.click(function () {
      openWindow($window);
    });
    $(".close-active-" + number).click(function () {
      closeWindow($window, $opener);
    });
    $window.on("keydown", function (event) {
      if (event.key === "Escape") {
        closeWindow($window, $opener);
      }
    });
  });

  // Keep the keyboard focus from being hidden behind another window
  $(".content").on("focusin", function (event) {
    if (event.target.matches(":focus-visible")) {
      bringToFront($(this));
    }
  });
});

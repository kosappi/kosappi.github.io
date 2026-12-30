$(function () {
  $("#content").draggable({
    handle: "div.title"

  });
});
$(function () {
  $(".nxtwdw").draggable();
});

// open window //

function openWindow(selector) {
  var win = $(selector).removeClass("close_window")[0];
  // On small screens the window opens below the main one, so bring it into view
  win.scrollIntoView({ block: "nearest" });
}

$(function () {
  $(".works-open").click(function () {
    openWindow(".works-window");
  });
});
$(function () {
  $(".education-open").click(function () {
    openWindow(".education-window");
  });
});
$(function () {
  $(".research-open").click(function () {
    openWindow(".research-window");
  });
});

// close window //

$(function () {
  $(".close-active-1").click(function () {
    $(".main-window").toggleClass("close_window");
  });
});
$(function () {
  $(".close-active-2").click(function () {
    $(".works-window").toggleClass("close_window");
  });
});
$(function () {
  $(".close-active-3").click(function () {
    $(".education-window").toggleClass("close_window");
  });
});
$(function () {
  $(".close-active-4").click(function () {
    $(".research-window").toggleClass("close_window");
  });
});

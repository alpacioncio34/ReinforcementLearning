#!/usr/bin/env python3
"""Find the player in each Geometry Dash frame with an OpenCV template.

Frames are processed in memory and never saved. The screen comes from the
desktop portal, because Wayland does not let X11 tools such as mss read it.

Keys (in the preview window):
    t  drag a box around the player and save it as template.png
    q  quit
"""
import os
from pathlib import Path
import signal
import sys

try:
    import cv2
    import numpy as np
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gio, GLib, Gst
except (ImportError, ValueError) as error:
    sys.exit(f"{error}\nThis needs a Python with cv2, numpy and gi.")


FRAME_RATE = 60  # maximum: the desktop only sends frames when the image changes
TEMPLATE_FILE = Path(__file__).with_name("template.png")
MATCH_THRESHOLD = 0.7  # 1.0 is a perfect match
TOKEN_FILE = Path.home() / ".cache" / "geometry_video_token"

PORTAL = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SCREENCAST = "org.freedesktop.portal.ScreenCast"
MONITOR_OR_WINDOW = 1 | 2
CURSOR_HIDDEN = 1
PERSIST_UNTIL_REVOKED = 2


def portal_request(bus, method, signature, args, options):
    """Call a portal method and wait for its Response signal."""
    token = f"geometry_{method}"
    sender = bus.get_unique_name()[1:].replace(".", "_")
    request_path = f"{PORTAL_PATH}/request/{sender}/{token}"
    loop = GLib.MainLoop()
    response = []

    def on_response(_bus, _sender, _path, _interface, _signal, params):
        response.extend(params.unpack())
        loop.quit()

    # Subscribe before calling, so the response cannot be missed.
    subscription = bus.signal_subscribe(
        PORTAL, "org.freedesktop.portal.Request", "Response", request_path,
        None, Gio.DBusSignalFlags.NONE, on_response,
    )
    try:
        options = {**options, "handle_token": GLib.Variant("s", token)}
        bus.call_sync(
            PORTAL, PORTAL_PATH, SCREENCAST, method,
            GLib.Variant(signature, (*args, options)),
            None, Gio.DBusCallFlags.NONE, -1, None,
        )
        loop.run()
    finally:
        bus.signal_unsubscribe(subscription)

    code, results = response
    if code != 0:
        sys.exit("Screen sharing was cancelled.")
    return results


def open_screencast(bus):
    """Return the PipeWire file descriptor and node id of the shared screen."""
    session = portal_request(
        bus, "CreateSession", "(a{sv})", (),
        {"session_handle_token": GLib.Variant("s", "geometry_session")},
    )["session_handle"]

    options = {
        "types": GLib.Variant("u", MONITOR_OR_WINDOW),
        "cursor_mode": GLib.Variant("u", CURSOR_HIDDEN),
        "persist_mode": GLib.Variant("u", PERSIST_UNTIL_REVOKED),
    }
    if TOKEN_FILE.exists():
        options["restore_token"] = GLib.Variant("s", TOKEN_FILE.read_text())
    portal_request(bus, "SelectSources", "(oa{sv})", (session,), options)

    results = portal_request(bus, "Start", "(osa{sv})", (session, ""), {})
    if "restore_token" in results:  # each token works only once
        TOKEN_FILE.parent.mkdir(exist_ok=True)
        TOKEN_FILE.write_text(results["restore_token"])

    reply, fds = bus.call_with_unix_fd_list_sync(
        PORTAL, PORTAL_PATH, SCREENCAST, "OpenPipeWireRemote",
        GLib.Variant("(oa{sv})", (session, {})),
        None, Gio.DBusCallFlags.NONE, -1, None, None,
    )
    return fds.get(reply.unpack()[0]), results["streams"][0][0]


def read_frames(source):
    """Yield the newest frame of a GStreamer source as a BGR array."""
    pipeline = Gst.parse_launch(
        f"{source} ! videorate drop-only=true max-rate={FRAME_RATE} "
        "! videoconvert ! video/x-raw,format=BGR "
        "! appsink name=sink max-buffers=1 drop=true sync=false"
    )
    sink = pipeline.get_by_name("sink")
    messages = pipeline.get_bus()
    pipeline.set_state(Gst.State.PLAYING)
    try:
        while True:
            sample = sink.emit("try-pull-sample", Gst.SECOND // 10)
            if sample:
                yield to_array(sample)
                continue
            message = messages.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
            if message and message.type == Gst.MessageType.ERROR:
                sys.exit(f"Capture failed: {message.parse_error()[0].message}")
            if message:
                return
            yield None  # the screen has not changed
    finally:
        pipeline.set_state(Gst.State.NULL)


def to_array(sample):
    caps = sample.get_caps().get_structure(0)
    width, height = caps.get_value("width"), caps.get_value("height")
    buffer = sample.get_buffer()
    data = np.frombuffer(buffer.extract_dup(0, buffer.get_size()), np.uint8)
    rows = data.reshape(height, -1)  # rows may end with padding bytes
    return rows[:, :width * 3].reshape(height, width, 3).copy()


def process_frame(frame, template):
    """Return the player's (x, y, width, height), or None if it is not found."""
    height, width = template.shape
    if height > frame.shape[0] or width > frame.shape[1]:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small_gray, small_template = (
        cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        for image in (gray, template)  # half size: about 4 times faster
    )
    scores = cv2.matchTemplate(small_gray, small_template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    return (2 * x, 2 * y, width, height) if score >= MATCH_THRESHOLD else None


def select_template(frame):
    """Let the user crop the player; return it in grayscale, or None."""
    x, y, width, height = cv2.selectROI("Select the player", frame)
    cv2.destroyWindow("Select the player")
    if not width or not height:
        return None
    crop = cv2.cvtColor(frame[y:y + height, x:x + width], cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(TEMPLATE_FILE), crop)
    return crop


def run(source):
    template = None
    if TEMPLATE_FILE.exists():
        template = cv2.imread(str(TEMPLATE_FILE), cv2.IMREAD_GRAYSCALE)
    frame = None
    for new_frame in read_frames(source):
        if new_frame is not None:
            frame = new_frame
            player = process_frame(frame, template) if template is not None else None
            preview = frame.copy()
            if player:
                x, y, width, height = player
                cv2.rectangle(preview, (x, y), (x + width, y + height), (0, 255, 0), 2)
            cv2.imshow("Geometry Dash", preview)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("t") and frame is not None:
            selected = select_template(frame)
            template = selected if selected is not None else template
    cv2.destroyAllWindows()


def main():
    Gst.init(None)
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl+C also works in the dialog
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    fd, node = open_screencast(bus)
    try:
        run(f"pipewiresrc fd={fd} path={node} do-timestamp=true")
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()

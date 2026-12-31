#!/usr/bin/python3
"""Record the screen (or one window) to frames/frame_XXXXXX.png.

Wayland does not let X11 tools such as mss read the screen (they get black
images), so this asks the desktop portal for a PipeWire stream instead.
The first run opens a dialog to choose what to share. Stop with Ctrl+C.
"""
import os
from pathlib import Path
import signal
import sys

try:
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gio, GLib, Gst
except (ImportError, ValueError) as error:
    sys.exit(f"{error}\nRun it with the system Python: /usr/bin/python3 {sys.argv[0]}")


FRAME_RATE = 60  # maximum: the desktop only sends frames when the image changes
OUTPUT_DIR = Path("frames")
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


def record(source):
    """Save the frames of a GStreamer source until Ctrl+C; return the count."""
    pipeline = Gst.parse_launch(
        f"{source} ! videorate drop-only=true max-rate={FRAME_RATE} "
        "! queue max-size-buffers=4 leaky=downstream "
        "! videoconvert n-threads=4 ! video/x-raw,format=RGB "
        "! pngenc compression-level=1 "
        "! multifilesink name=sink post-messages=true"
    )
    pipeline.get_by_name("sink").set_property(
        "location", str(OUTPUT_DIR / "frame_%06d.png")
    )
    loop = GLib.MainLoop()
    state = {"frames": 0, "error": None}

    def on_message(_bus, message):
        if message.type == Gst.MessageType.ELEMENT:
            structure = message.get_structure()
            if structure.get_name() == "GstMultiFileSink":
                state["frames"] += 1
                print(structure.get_string("filename"))
        elif message.type == Gst.MessageType.ERROR:
            state["error"] = message.parse_error()[0].message
            loop.quit()
        elif message.type == Gst.MessageType.EOS:
            loop.quit()

    message_bus = pipeline.get_bus()
    message_bus.add_signal_watch()
    message_bus.connect("message", on_message)
    GLib.unix_signal_add(GLib.PRIORITY_HIGH, signal.SIGINT, loop.quit)

    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    finally:
        pipeline.set_state(Gst.State.NULL)
    if state["error"]:
        sys.exit(f"Capture failed: {state['error']}")
    return state["frames"]


def main():
    Gst.init(None)
    OUTPUT_DIR.mkdir(exist_ok=True)
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl+C also works in the dialog
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    fd, node = open_screencast(bus)
    try:
        frames = record(f"pipewiresrc fd={fd} path={node} do-timestamp=true")
    finally:
        os.close(fd)
    print(f"\nStopped after {frames} frames.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Capture Geometry Dash and show what the perception finds in each frame.

The screen comes from the desktop portal, because Wayland does not let X11
tools such as mss read it. Play in fullscreen: the frame must be only the game.

    geometry_video.py                     live preview
    geometry_video.py --record clip.mp4   save what is played, Ctrl+C to stop
    geometry_video.py clip.mp4            preview of a recording

Keys (in the preview window):
    t      drag a box around the player and save it as template.png. It must be
           standing (not turned), so a recording is the easiest place to do it
    space  pause
    q      quit
"""
import argparse
import os
from pathlib import Path
import signal
import sys
import time

try:
    import cv2
    import numpy as np
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gio, GLib, Gst
except (ImportError, ValueError) as error:
    sys.exit(f"{error}\nThis needs a Python with cv2, numpy and gi.")

from perception import BLOCKS_HIGH, PLAYER_OFFSET, Perception, draw


FRAME_RATE = 60  # maximum: the desktop only sends frames when the image changes
RECORD_RATE = 30  # enough to check the perception, and lighter for the game
TEMPLATE_FILE = Path(__file__).with_name("template.png")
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


def read_frames(source, frame_rate=FRAME_RATE):
    """Yield the newest frame of a GStreamer source as a BGR array."""
    pipeline = Gst.parse_launch(
        f"{source} ! videorate drop-only=true max-rate={frame_rate} "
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


def load_template():
    """Return the saved picture of the player, or None."""
    return cv2.imread(str(TEMPLATE_FILE)) if TEMPLATE_FILE.exists() else None


def crop_player(frame, bottom):
    """Crop the player, given roughly where its feet are.

    Its size and its column are known, so only the height has to be found: the
    feet touch the closest white line.
    """
    side = frame.shape[0] / BLOCKS_HIGH
    left = round(frame.shape[1] / 2 - (PLAYER_OFFSET + 0.5) * side)
    reach = round(0.3 * side)
    top = max(0, bottom - reach)
    rows = frame[top:bottom + reach, left:left + round(side)].min(axis=2)
    white = np.flatnonzero(np.median(rows, axis=1) > 130)
    if white.size:
        bottom = top + int(white[np.abs(white + top - bottom).argmin()])
        while bottom > top and np.median(rows[bottom - top - 1]) > 130:
            bottom -= 1  # the first row of the line
    return frame[max(0, bottom - round(side)):bottom, left:left + round(side)].copy()


def select_template(frame):
    """Let the user mark the player; save it and return it, or None."""
    _, y, width, height = cv2.selectROI("Select the player", frame)
    cv2.destroyWindow("Select the player")
    if not width or not height:
        return None
    crop = crop_player(frame, y + height)
    cv2.imwrite(str(TEMPLATE_FILE), crop)
    return crop


def read_clip(path):
    """Yield the frames of a recording at its own speed."""
    clip = cv2.VideoCapture(str(path))
    if not clip.isOpened():
        sys.exit(f"Cannot open {path}")
    period = 1 / (clip.get(cv2.CAP_PROP_FPS) or FRAME_RATE)
    while True:
        start = time.monotonic()
        ok, frame = clip.read()
        if not ok:
            return
        yield frame
        time.sleep(max(0, period - (time.monotonic() - start)))


def preview(frames):
    template = load_template()
    perception = Perception(template) if template is not None else None
    if perception is None:
        print("There is no template.png yet: press t and mark the player.")
    frame, paused = None, False
    frames = iter(frames)
    while True:
        new_frame = None if paused else next(frames, False)
        if new_frame is False:
            break
        if new_frame is not None:
            frame = new_frame
            cv2.imshow("Geometry Dash", draw(perception(frame)) if perception else frame)
        key = cv2.waitKey(20 if paused else 1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            paused = not paused
        if key == ord("t") and frame is not None:
            selected = select_template(frame)
            if selected is not None:
                perception = Perception(selected)
    cv2.destroyAllWindows()


def record(frames, path):
    """Save frames as a video, repeating them while the screen is static."""
    writer, last, written, start = None, None, 0, None
    print("Recording, press Ctrl+C to stop.")
    try:
        for frame in frames:
            last = frame if frame is not None else last
            if last is None:
                continue
            if writer is None:
                size = last.shape[1], last.shape[0]
                codec = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(path), codec, RECORD_RATE, size)
                if not writer.isOpened():
                    sys.exit(f"Cannot write {path}")
                start = time.monotonic()
            while written <= (time.monotonic() - start) * RECORD_RATE:
                writer.write(last)
                written += 1
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
            print(f"Saved {written / RECORD_RATE:.0f} seconds in {path}")


def live_frames(frame_rate=FRAME_RATE):
    """Yield the frames of the screen chosen by the user; None if it is static."""
    Gst.init(None)
    handler = signal.signal(signal.SIGINT, signal.SIG_DFL)  # for the dialog
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    fd, node = open_screencast(bus)
    signal.signal(signal.SIGINT, handler)
    try:
        yield from read_frames(
            f"pipewiresrc fd={fd} path={node} do-timestamp=true", frame_rate)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description="Preview or record Geometry Dash.")
    parser.add_argument("clip", nargs="?", help="recording to preview")
    parser.add_argument("--record", metavar="FILE", help="save the screen as a video")
    args = parser.parse_args()
    if args.record:
        record(live_frames(RECORD_RATE), args.record)
    else:
        preview(read_clip(args.clip) if args.clip else live_frames())


if __name__ == "__main__":
    main()

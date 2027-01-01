"""Turn a Geometry Dash frame into the player, the obstacles and their distances.

Only the cube is supported. No machine learning here: the classic levels draw
every object with a white outline and a black filling, whatever the background
colour is, so two masks (white and black) are enough to find the shapes.

Distances are in blocks (the side of the cube). The game is always 320 units
high and a block is 30, so the frame must be the whole game and nothing else:
play in fullscreen.

    dx  from the centre of the player to the left side of the obstacle
    dy  from the bottom of the player to the top of the obstacle (up is positive)
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

BLOCK = 32  # pixels per block in the reduced image where everything is searched
BLOCKS_HIGH = 320 / 30
PLAYER_OFFSET = 75 / 30  # the camera keeps the player this far left of the centre

WHITE = 130  # darkest channel of an outline
BLACK = 40  # brightest channel of a filling
CUT = 5  # without this border, a turned cube shows no background
PLAYER_THRESHOLD = 0.6
SPIKE_THRESHOLD = 0.55
ANGLES = range(0, 360, 15)
VIEW_BEHIND, VIEW_AHEAD = 2, 11  # blocks; farther objects are still fading in
HUD_HEIGHT = 0.6  # blocks at the top covered by the progress bar

SOLID, HAZARD = 0, 1


@dataclass
class Obstacle:
    kind: int  # SOLID: can be landed on, its sides kill. HAZARD: always kills
    dx: float
    dy: float
    width: float
    height: float


@dataclass
class Scene:
    """What is seen in one frame."""
    in_game: bool = False  # the progress bar is visible
    progress: float = 0.0  # 0 to 1
    player: tuple | None = None  # centre (x, y), in reduced pixels
    ground: float = 0.0  # height of the player over the ground
    obstacles: list = field(default_factory=list)
    image: np.ndarray | None = None  # the reduced frame


def reduce(frame):
    """Resize a frame so that a block measures BLOCK pixels."""
    scale = BLOCK * BLOCKS_HIGH / frame.shape[0]
    size = round(frame.shape[1] * scale), round(frame.shape[0] * scale)
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def runs(line):
    """Return the (start, end) of every group of True values."""
    edges = np.flatnonzero(np.diff(np.r_[0, line.astype(np.int8), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def triangle(height, turns):
    """Draw the two slopes of a spike, rotated by quarter turns."""
    image = np.zeros((height + 4, BLOCK + 2), np.uint8)
    corners = np.array([[BLOCK // 2 + 1, 2], [2, height + 1], [BLOCK, height + 1]])
    cv2.polylines(image, [corners[[1, 0, 2]]], False, 255, 2)
    return np.rot90(cv2.GaussianBlur(image, (3, 3), 0), turns).copy()


SPIKES = [triangle(BLOCK - 2, turns) for turns in range(4)] + [triangle(13, 0)]


class Perception:
    def __init__(self, template):
        """template: BGR crop of the cube standing on the ground."""
        side = BLOCK
        cube = cv2.resize(template, (side, side), interpolation=cv2.INTER_AREA)
        centre = ((side - 1) / 2, (side - 1) / 2)
        self.cubes = [
            cv2.warpAffine(cube, cv2.getRotationMatrix2D(centre, angle, 1),
                           (side, side))[CUT:-CUT, CUT:-CUT]
            for angle in ANGLES
        ]
        self.last = None  # (y, index of the angle) of the last player found

    def __call__(self, frame):
        image = reduce(frame)
        blue, green, red = cv2.split(image)  # faster than numpy's min and max
        white = cv2.min(cv2.min(blue, green), red) > WHITE
        bright = cv2.max(cv2.max(blue, green), red)
        scene = Scene(image=image)
        scene.progress = find_progress(image, white)
        scene.in_game = scene.progress is not None
        if not scene.in_game:
            scene.progress = 0.0
            self.last = None
            return scene
        scene.player = self.find_player(image)
        if scene.player:
            white[:round(HUD_HEIGHT * BLOCK)] = False
            find_obstacles(scene, white, bright)
        return scene

    def find_player(self, image):
        """Search the column of the player, first near its last position."""
        middle = image.shape[1] / 2 - PLAYER_OFFSET * BLOCK
        left = round(middle - 0.75 * BLOCK)
        strip = image[:, left:left + round(1.5 * BLOCK)]
        everywhere = 0, strip.shape[0], range(len(self.cubes))
        attempts = [everywhere]
        if self.last:
            y, angle = self.last
            near = [(angle + i) % len(self.cubes) for i in range(-3, 4)]
            attempts.insert(0, (max(0, y - BLOCK), y + 2 * BLOCK, near))
        for top, bottom, angles in attempts:
            best = PLAYER_THRESHOLD, None
            area = strip[top:bottom]
            if area.shape[0] < BLOCK:
                continue
            for angle in angles:
                scores = cv2.matchTemplate(area, self.cubes[angle], cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score > best[0]:
                    best = score, (x, y + top, angle)
            if best[1]:
                x, y, angle = best[1]
                self.last = y, angle
                return left + x + BLOCK / 2 - CUT, y + BLOCK / 2 - CUT
        self.last = None
        return None


def find_progress(image, white):
    """Return the filled part of the progress bar, or None if it is not there."""
    centre = image.shape[1] / 2
    rows = []
    for y in range(round(HUD_HEIGHT * BLOCK)):
        for start, end in runs(white[y]):
            if 6 * BLOCK < end - start < 8 * BLOCK \
                    and abs((start + end) / 2 - centre) < BLOCK / 4:
                rows.append((y, start, end))
    if not rows or not 5 <= rows[-1][0] - rows[0][0] <= 14:
        return None
    (top, start, end), bottom = rows[0], rows[-1][0]
    inside = image[(top + bottom) // 2, start + 3:end - 3].astype(int)
    # The filled part ends where the colour stops being like the one at the left.
    other = np.abs(inside - np.median(inside[:3], axis=0)).sum(axis=1) > 120
    change = np.flatnonzero(other[:-2] & other[1:-1] & other[2:])
    if change.size:
        return int(change[0]) / len(inside)
    return 1.0 if np.median(inside.max(axis=1)) > 190 else 0.0  # the empty bar is dark


def find_spikes(white):
    """Return the (left, top, right, bottom) of every spike."""
    # Without the straight lines, only the slopes are left.
    mask = white.astype(np.uint8) * 255
    length = BLOCK // 3
    for shape in ((1, length), (length, 1)):
        mask = cv2.subtract(mask, cv2.morphologyEx(
            white.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones(shape, np.uint8)))
    image = cv2.GaussianBlur(mask, (3, 3), 0)
    found = []
    for spike in SPIKES:
        scores = cv2.matchTemplate(image, spike, cv2.TM_CCOEFF_NORMED)
        peaks = (scores == cv2.dilate(scores, np.ones((9, 9)))) & (scores > SPIKE_THRESHOLD)
        height, width = spike.shape
        for y, x in np.argwhere(peaks):
            found.append((scores[y, x], x + 1, y + 1, x + width - 1, y + height - 1))
    spikes = []
    for _, *box in sorted(found, reverse=True):  # the best one of each place
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if all(abs(x - (a + c) / 2) > 0.7 * BLOCK or abs(y - (b + d) / 2) > BLOCK / 2
               for a, b, c, d in spikes):
            spikes.append(tuple(int(value) for value in box))
    return spikes


def find_lines(bright, white):
    """Return (y, left, right, is_top) for every horizontal outline."""
    long = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((1, round(0.85 * BLOCK)), np.uint8))
    lines = []
    _, _, stats, _ = cv2.connectedComponentsWithStats(long, connectivity=8)
    for left, y, width, height, _ in stats[1:].tolist():
        if height > 6:  # a white area, not an outline
            continue
        above = bright[max(0, y - 4):max(1, y - 1), left:left + width]
        below = bright[y + height + 1:y + height + 4, left:left + width]
        is_top = below.size == 0 or np.median(below) <= np.median(above)
        lines.append((y + height / 2, left, left + width, is_top))
    return sorted(lines)


def has_wall(white, y, left, right):
    """Tell if a vertical outline goes down from one end of a line."""
    rows = slice(int(y) + 3, int(y) + 12)
    return any(white[rows, max(0, x - 4):x + 4].any(axis=1).mean() > 0.8
               and white[rows, max(0, x - 4):x + 4].mean(axis=0).max() > 0.8
               for x in (left, right))


def find_pits(black, y, left, right):
    """Return the (start, end) of the black spikes standing on a line."""
    y = int(y)
    low = black[max(0, y - 7):y - 2, left:right]
    high = black[max(0, y - 24):max(1, y - 19), left:right]
    if not low.size:
        return []
    dark = (low.mean(axis=0) > 0.5) & (high.mean(axis=0) < 0.5)
    dark = cv2.morphologyEx(dark.astype(np.uint8)[None], cv2.MORPH_CLOSE,
                            np.ones((1, 9), np.uint8))[0]
    return [(left + a, left + b) for a, b in runs(dark) if b - a > 0.6 * BLOCK]


def find_obstacles(scene, white, bright):
    """Fill in the ground and the obstacles, sorted by distance."""
    px, py = scene.player
    black = bright < BLACK
    height, width = white.shape
    feet = py + BLOCK / 2
    lines = find_lines(bright, white)
    start = max(0, round(px - VIEW_BEHIND * BLOCK))
    end = round(px + VIEW_AHEAD * BLOCK)
    boxes = [(HAZARD, left + start, top, right + start, bottom)
             for left, top, right, bottom in find_spikes(white[:, start:end])]
    black = black.copy()
    for _, left, top, right, bottom in boxes:
        black[top:bottom, max(0, left):right] = False  # a spike is not a pit

    # The ground is the lowest line, if there is no outline under it. Objects
    # standing on it can split it into pieces.
    ground = None
    if lines and not white[int(lines[-1][0]) + 5:].any():
        y = lines[-1][0]
        pieces = [line for line in lines if line[0] > y - 3]
        length = sum(right - left for _, left, right, _ in pieces)
        under_player = y > feet - 4 and any(
            left < px < right for _, left, right, _ in pieces)
        if length > 4 * BLOCK and (under_player or any(piece[3] for piece in pieces)
                                   or find_pits(black, y, 0, width)):
            ground = y
    if ground is not None:
        lines = [line for line in lines if line[0] < ground - 3]
        boxes += [(HAZARD, a, ground - 11, b, ground)
                  for a, b in find_pits(black, ground, 0, width)]
    scene.ground = ((ground if ground is not None else height) - feet) / BLOCK
    floor = ground if ground is not None else height

    used = set()
    for index, (y, left, right, is_top) in enumerate(lines):
        # Under the bottom of a block there can be another block, or only
        # hanging spikes, which are as dark as a filling.
        hanging = any(kind == HAZARD and abs(top - y) < 6 and a < right and b > left
                      for kind, a, top, b, _ in boxes)
        if not is_top or (index in used and hanging
                          and not has_wall(white, y, left, right)):
            continue
        bottom = floor
        for other, (y2, left2, right2, _) in enumerate(lines[index + 1:], index + 1):
            overlap = min(right, right2) - max(left, left2)
            if y2 > y + 6 and overlap > 0.5 * min(right - left, right2 - left2):
                used.add(other)
                if overlap > 0.5 * (right - left):
                    bottom = y2
                    break
        boxes.append((SOLID, left, y, right, bottom))
        boxes += [(HAZARD, a, y - 11, b, y) for a, b in find_pits(black, y, left, right)]
    for index, (y, left, right, is_top) in enumerate(lines):
        if not is_top and index not in used:  # a ceiling: its top is off screen
            boxes.append((SOLID, left, 0, right, y))

    for kind, left, top, right, bottom in boxes:
        if right < px - VIEW_BEHIND * BLOCK or left > px + VIEW_AHEAD * BLOCK:
            continue
        scene.obstacles.append(Obstacle(
            kind, (left - px) / BLOCK, (feet - top) / BLOCK,
            (right - left) / BLOCK, (bottom - top) / BLOCK))
    scene.obstacles.sort(key=lambda obstacle: obstacle.dx)


def draw(scene):
    """Return the reduced frame with everything that was found."""
    image = scene.image.copy()
    if not scene.player:
        return image
    px, py = scene.player
    feet = py + BLOCK / 2
    for obstacle in scene.obstacles:
        left, top = px + obstacle.dx * BLOCK, feet - obstacle.dy * BLOCK
        corners = (round(left), round(top)), (
            round(left + obstacle.width * BLOCK), round(top + obstacle.height * BLOCK))
        colour = (0, 0, 255) if obstacle.kind == HAZARD else (0, 255, 255)
        cv2.rectangle(image, *corners, colour, 1)
    ground = round(feet + scene.ground * BLOCK)
    cv2.line(image, (0, ground), (image.shape[1], ground), (255, 255, 0), 1)
    cv2.circle(image, (round(px), round(py)), BLOCK // 2, (0, 255, 0), 2)
    return image

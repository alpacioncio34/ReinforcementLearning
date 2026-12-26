import math

HALF_WIDTH = 45

def center(t):
    """Distance from the middle of the map to the road's center line, at angle t.
    The waves make the bends: bigger numbers = sharper left AND right turns."""
    return 245 + 40 * math.cos(4 * t) + 15 * math.sin(3 * t)

class Car:
    """Wavy loop: the road is a band around the center line."""

    def reset(self):
        self.x, self.y, self.angle = 0.0, -center(-math.pi / 2), 0.0
        return self.sensors()

    def on_road(self, x, y):
        return abs(math.hypot(x, y) - center(math.atan2(y, x))) < HALF_WIDTH

    def distance(self, offset):
        """Walk along a ray until it leaves the road. Returns 0..1."""
        a, d = self.angle + offset, 0
        while d < 200 and self.on_road(self.x + d * math.cos(a),
                                       self.y + d * math.sin(a)):
            d += 4
        return d / 200

    def sensors(self):
        """THE INPUTS: [left, front, right]"""
        return [self.distance(0.8), self.distance(0), self.distance(-0.8)]

    def step(self, action):
        """action: 0 = left, 1 = straight, 2 = right"""
        before = math.atan2(self.y, self.x)
        self.angle += (0.12, 0.0, -0.12)[action]
        self.x += 6 * math.cos(self.angle)
        self.y += 6 * math.sin(self.angle)

        turned = math.atan2(self.y, self.x) - before
        turned = math.atan2(math.sin(turned), math.cos(turned))
        crashed = not self.on_road(self.x, self.y)
        reward = -1.0 if crashed else turned * 20   # progress around the track
        return self.sensors(), reward, crashed


if __name__ == "__main__":
    import random
    env = Car()
    state = env.reset()
    crashed, t = False, 0
    while not crashed and t < 400:
        action = random.randrange(3)        # <- your agent goes here
        print(t, "inputs:", [round(v, 2) for v in state], "action:", action)
        state, reward, crashed = env.step(action)
        t += 1
    print("crashed" if crashed else "survived", "after", t, "steps")

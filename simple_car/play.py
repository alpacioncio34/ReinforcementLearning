import math
import pygame
from car_env import Car, HALF_WIDTH, center

W, H = 720, 720

def to_screen(x, y):
    return W / 2 + x, H / 2 - y

def edge(side):
    """Points along one edge of the road: side = +1 outer, -1 inner."""
    points = []
    for i in range(360):
        t = math.radians(i)
        r = center(t) + side * HALF_WIDTH
        points.append(to_screen(r * math.cos(t), r * math.sin(t)))
    return points

def draw(screen, font, env, state):
    screen.fill((40, 110, 60))
    pygame.draw.polygon(screen, (70, 70, 75), edge(1))
    pygame.draw.polygon(screen, (40, 110, 60), edge(-1))

    car = to_screen(env.x, env.y)
    for offset, value in zip((0.8, 0, -0.8), state):      # the sensor rays
        a, d = env.angle + offset, value * 200
        end = to_screen(env.x + d * math.cos(a), env.y + d * math.sin(a))
        pygame.draw.line(screen, (255, 220, 0), car, end, 2)
        pygame.draw.circle(screen, (255, 80, 80), end, 4)
    pygame.draw.circle(screen, (80, 180, 255), car, 9)

    text = "left {:.2f}   front {:.2f}   right {:.2f}".format(*state)
    screen.blit(font.render(text, True, (255, 255, 255)), (W/2 - 140, H/2 - 10))
    pygame.display.flip()

def keyboard(state):
    """Your agent will replace this: take the inputs, return 0, 1 or 2."""
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]:
        return 0
    if keys[pygame.K_RIGHT]:
        return 2
    return 1

def main(policy=keyboard):
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    font = pygame.font.Font(None, 26)
    clock = pygame.time.Clock()
    env = Car()
    state = env.reset()
    while True:
        if any(e.type == pygame.QUIT for e in pygame.event.get()):
            break
        state, reward, crashed = env.step(policy(state))
        if crashed:
            state = env.reset()
        draw(screen, font, env, state)
        clock.tick(30)                                    # frames per second
    pygame.quit()

if __name__ == "__main__":
    main()
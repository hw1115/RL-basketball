# -*- coding: utf-8 -*-
"""
Basketball RL Environment (Penalty Reinforced)

- 림 위에서 떨어질 때는 튕기지 않고 자연스럽게 통과
- 초기 파워 크게 설정
- GRACE_PERIOD 후 가만히 있으면 패널티 강화
- 슛 안 하고 종료되면 큰 페널티 추가
"""

import sys
import math
import pygame
import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# --- Game Configuration ---
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600

# Colors
COLOR_BACKGROUND = "#E0E0E0"
COLOR_LINES = "#C0C0C0"
COLOR_BALL = "#FF8C00"
COLOR_BACKBOARD = "#FFFFFF"
COLOR_RIM = "#FF6347"
COLOR_TEXT = "#333333"

# Physics
GRAVITY = 15.0
BALL_RADIUS = 15
BALL_BOUNCE = 0.7
RIM_BOUNCE = 0.8
BACKBOARD_BOUNCE = 0.6
LAUNCH_POSITION = (100, SCREEN_HEIGHT / 2)
MAX_LAUNCH_POWER = 1000
POWER_INCREMENT = 15
ANGLE_INCREMENT = 0.05  # radians

# --- RL Gameplay Constants ---
GRACE_PERIOD_STEPS = 90  # 약 1.5초 동안 감점 없음
MAX_AIMING_STEPS = 180   # 3초 이상 조준하면 강제 종료


# --- Game Class ---
class BasketballGame:
    def __init__(self):
        self.game_state = "aiming"  # "aiming", "shot_in_progress", "ended"
        self.is_scored = False
        self.has_shot = False
        self.steps_in_shot = 0

        self.ball_pos = [0, 0]
        self.ball_vel = [0, 0]

        self.pass_through_line = False
        self.launch_angle = math.pi / 4
        self.launch_power = MAX_LAUNCH_POWER * 0.7  # 초기 파워 크게

        self.backboard_rect = pygame.Rect(0, 0, 0, 0)
        self.rim_rect = pygame.Rect(0, 0, 0, 0)

        self.reset()

    def reset(self):
        self.ball_pos = list(LAUNCH_POSITION)
        self.ball_vel = [0, 0]
        self.game_state = "aiming"
        self.is_scored = False
        self.has_shot = False
        self.pass_through_line = False
        self.steps_in_shot = 0

        # 랜덤 림 높이
        min_hoop_y = SCREEN_HEIGHT // 2 - 125
        max_hoop_y = SCREEN_HEIGHT // 2 + 50
        random_y_top = random.randint(min_hoop_y, max_hoop_y)

        self.backboard_rect = pygame.Rect(SCREEN_WIDTH - 100, random_y_top, 10, 150)
        self.rim_rect = pygame.Rect(
            self.backboard_rect.left - 80, self.backboard_rect.top + 65, 80, 5
        )

    def shoot_ball(self):
        self.game_state = "shot_in_progress"
        self.has_shot = True
        self.ball_vel[0] = self.launch_power * math.cos(self.launch_angle)
        self.ball_vel[1] = -self.launch_power * math.sin(self.launch_angle)

    def update(self, dt):
        if self.game_state != "shot_in_progress":
            return

        self.steps_in_shot += 1
        self.ball_vel[1] += GRAVITY
        self.ball_pos[0] += self.ball_vel[0] * dt
        self.ball_pos[1] += self.ball_vel[1] * dt

        self.check_collisions()

        # 종료 조건
        is_off_screen = (
            self.ball_pos[0] < -BALL_RADIUS
            or self.ball_pos[0] > SCREEN_WIDTH + BALL_RADIUS
            or self.ball_pos[1] > SCREEN_HEIGHT + BALL_RADIUS
        )
        is_stopped = (
            self.ball_pos[1] > SCREEN_HEIGHT - 60
            and abs(self.ball_vel[0]) < 1
            and abs(self.ball_vel[1]) < 1
        )
        max_steps_reached = self.steps_in_shot > 300

        if is_off_screen or is_stopped or max_steps_reached:
            self.game_state = "ended"

    def check_collisions(self):
        ball_rect = pygame.Rect(
            self.ball_pos[0] - BALL_RADIUS,
            self.ball_pos[1] - BALL_RADIUS,
            BALL_RADIUS * 2,
            BALL_RADIUS * 2,
        )

        # 바닥 충돌
        if ball_rect.bottom >= SCREEN_HEIGHT - 50:
            self.ball_vel[1] *= -BALL_BOUNCE
            self.ball_pos[1] = SCREEN_HEIGHT - 50 - BALL_RADIUS

        # 림 통과 체크 (득점 로직)
        if not self.is_scored:
            if ball_rect.centerx > self.rim_rect.left and ball_rect.centerx < self.rim_rect.right:
                if self.ball_pos[1] < self.rim_rect.top and not self.pass_through_line:
                    self.pass_through_line = True
                if self.ball_pos[1] > self.rim_rect.top and self.pass_through_line:
                    self.is_scored = True
                    self.game_state = "ended"
                    return

        # 백보드 충돌
        if not self.is_scored and ball_rect.colliderect(self.backboard_rect):
            self.ball_vel[0] *= -BACKBOARD_BOUNCE
            self.ball_pos[0] = (
                self.backboard_rect.left - BALL_RADIUS
                if self.ball_vel[0] > 0
                else self.backboard_rect.right + BALL_RADIUS
            )

        # 림 충돌 (위에서 떨어질 때는 무시)
        if not self.is_scored and ball_rect.colliderect(self.rim_rect):
            if self.ball_pos[1] < self.rim_rect.top and self.ball_vel[1] > 0:
                return  # 위에서 떨어질 때는 충돌 무시
            else:
                if self.ball_vel[1] > 0:  # 내려올 때
                    self.ball_pos[1] = self.rim_rect.top - BALL_RADIUS
                else:  # 올라갈 때
                    self.ball_pos[1] = self.rim_rect.bottom + BALL_RADIUS
                self.ball_vel[1] *= -RIM_BOUNCE


# --- Gymnasium Environment Class ---
class BasketballEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None):
        super().__init__()
        self.game = BasketballGame()
        self.render_mode = render_mode
        self.window = None
        self.clock = None
        self.last_dist_to_rim = 0
        self.aiming_steps = 0

        self.observation_space = spaces.Box(
            low=np.array([-1.0] * 6 + [0.0], dtype=np.float32),
            high=np.array([1.0] * 6 + [1.0], dtype=np.float32),
        )
        self.action_space = spaces.Discrete(5)

    def _get_obs(self):
        rim_center_x = self.game.rim_rect.left + self.game.rim_rect.width / 2
        rim_center_y = self.game.rim_rect.top
        return np.array(
            [
                (self.game.ball_pos[0] / SCREEN_WIDTH) * 2 - 1,
                (self.game.ball_pos[1] / SCREEN_HEIGHT) * 2 - 1,
                np.clip(self.game.ball_vel[0] / 500.0, -1.0, 1.0),
                np.clip(self.game.ball_vel[1] / 500.0, -1.0, 1.0),
                (rim_center_x / SCREEN_WIDTH) * 2 - 1,
                (rim_center_y / SCREEN_HEIGHT) * 2 - 1,
                float(self.game.is_scored),
            ],
            dtype=np.float32,
        )

    def _get_info(self):
        return {"is_scored": self.game.is_scored}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.game.reset()
        self.aiming_steps = 0
        rim_center_x = self.game.rim_rect.left + self.game.rim_rect.width / 2
        rim_center_y = self.game.rim_rect.top
        self.last_dist_to_rim = np.linalg.norm(
            np.array(self.game.ball_pos) - np.array([rim_center_x, rim_center_y])
        )
        return self._get_obs(), self._get_info()

    def step(self, action):
        reward = 0
        terminated = False

        if self.game.game_state == "aiming":
            self.aiming_steps += 1
            if action == 0:
                self.game.launch_angle += ANGLE_INCREMENT
            elif action == 1:
                self.game.launch_angle -= ANGLE_INCREMENT
            elif action == 2:
                self.game.launch_power += POWER_INCREMENT
            elif action == 3:
                self.game.launch_power -= POWER_INCREMENT
            elif action == 4:
                self.game.shoot_ball()
                reward += 1.0

            self.game.launch_angle = np.clip(self.game.launch_angle, 0, math.pi / 2)
            self.game.launch_power = np.clip(self.game.launch_power, 0, MAX_LAUNCH_POWER)

            # 패널티 강화
            if self.aiming_steps > GRACE_PERIOD_STEPS:
                reward -= 0.05

            # 너무 오래 조준만 하면 강제 종료 + 큰 페널티
            if self.aiming_steps > MAX_AIMING_STEPS:
                self.game.game_state = "ended"
                reward -= 5.0

        if self.game.game_state == "shot_in_progress":
            self.game.update(1.0 / self.metadata["render_fps"])
            rim_center_x = self.game.rim_rect.left + self.game.rim_rect.width / 2
            rim_center_y = self.game.rim_rect.top
            current_dist = np.linalg.norm(
                np.array(self.game.ball_pos) - np.array([rim_center_x, rim_center_y])
            )
            reward += (self.last_dist_to_rim - current_dist) * 0.5
            self.last_dist_to_rim = current_dist

        if self.game.game_state == "ended":
            terminated = True
            if self.game.is_scored:
                reward += 15.0
            else:
                # 슛 안 하고 종료된 경우
                if not self.game.has_shot:
                    reward -= 5.0
                else:
                    final_dist_norm = self.last_dist_to_rim / SCREEN_WIDTH
                    reward -= 1.0 * final_dist_norm

        return self._get_obs(), reward, terminated, False, self._get_info()

    def render(self):
        if self.render_mode is None:
            return
        if self.window is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.window = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
                pygame.display.set_caption("Basketball RL Environment")
            else:
                self.window = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        if self.clock is None:
            self.clock = pygame.time.Clock()

        self.window.fill(pygame.Color(COLOR_BACKGROUND))
        pygame.draw.line(
            self.window,
            pygame.Color(COLOR_LINES),
            (0, SCREEN_HEIGHT - 50),
            (SCREEN_WIDTH, SCREEN_HEIGHT - 50),
            5,
        )
        pygame.draw.circle(
            self.window,
            pygame.Color(COLOR_BALL),
            (int(self.game.ball_pos[0]), int(self.game.ball_pos[1])),
            BALL_RADIUS,
        )
        pygame.draw.rect(self.window, pygame.Color(COLOR_BACKBOARD), self.game.backboard_rect)
        pygame.draw.rect(self.window, pygame.Color(COLOR_RIM), self.game.rim_rect, 0, 4)

        if self.render_mode == "human":
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        elif self.render_mode == "rgb_array":
            return np.transpose(np.array(pygame.surfarray.pixels3d(self.window)), axes=(1, 0, 2))

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None


if __name__ == "__main__":
    env = BasketballEnv(render_mode="human")
    obs, info = env.reset()
    done = False
    total_reward = 0
    print("--- Environment Test ---")

    while not done:
        action = -1
        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP]:
            action = 2
        elif keys[pygame.K_DOWN]:
            action = 3
        elif keys[pygame.K_LEFT]:
            action = 1
        elif keys[pygame.K_RIGHT]:
            action = 0
        elif keys[pygame.K_SPACE]:
            action = 4

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True

        if action != -1:
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

        env.render()

        if terminated or truncated:
            print(f"Episode finished. Total Reward: {total_reward:.2f}")
            total_reward = 0
            obs, info = env.reset()

    env.close()
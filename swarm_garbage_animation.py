"""
Real-time animation demonstrating a swarm of robots collecting floating garbage.

Usage:
    python swarm_garbage_animation.py

Requirements:
    - numpy
    - matplotlib
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


@dataclass
class Robot:
    identifier: int
    position: np.ndarray
    trail: List[Tuple[float, float]] = field(default_factory=list)
    carrying: bool = False
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    phase: float = 0.0

    def log_position(self) -> None:
        self.trail.append(tuple(self.position))
        if len(self.trail) > 200:
            self.trail.pop(0)


class SwarmSimulation:
    def __init__(
        self,
        n_robots: int = 15,
        n_trash: int = 30,
        world_size: Tuple[int, int] = (300, 180),
        seed: int = 3,
    ) -> None:
        self.world_size = world_size
        rng = np.random.default_rng(seed)
        self.robots = []
        for idx in range(n_robots):
            robot = Robot(
                identifier=idx,
                position=rng.uniform([0, 0], world_size, size=2),
            )
            robot.phase = rng.uniform(0, 2 * np.pi)
            robot.log_position()
            self.robots.append(robot)
        self.trash = rng.uniform([0, 0], world_size, size=(n_trash, 2))
        self.trash_total = n_trash
        self.vision_radius = 18.0
        self.step_size = 1.5
        self.cohesion_weight = 0.08
        self.jitter = 0.25
        self.rng = np.random.default_rng(seed + 101)
        self.collected_total = 0
        self.drop_off = np.array([world_size[0] * 0.1, world_size[1] * 0.5])
        self.drop_radius = 3.0
        self.coverage_shape = (120, 72)
        self.coverage = np.zeros(self.coverage_shape, dtype=float)
        self.coverage_decay = 0.995
        self.trash_signals: List[dict] = []
        self.tick = 0

    def step(self) -> None:
        self.decay_signals()
        self.coverage *= self.coverage_decay
        for robot in self.robots:
            direction = np.zeros(2)
            if robot.carrying:
                direction += self.drop_off - robot.position
                if np.linalg.norm(direction) <= self.step_size:
                    robot.position = self.drop_off.copy()
                    robot.carrying = False
                    self.collected_total += 1
                    robot.log_position()
                    continue
            else:
                distances = (
                    np.linalg.norm(self.trash - robot.position, axis=1)
                    if len(self.trash)
                    else np.array([])
                )
                if len(distances) and distances.min() <= self.vision_radius:
                    target_idx = np.argmin(distances)
                    if self.should_pursue(robot, target_idx):
                        target_vec = self.trash[target_idx] - robot.position
                        direction += target_vec
                        if distances[target_idx] <= self.step_size:
                            robot.carrying = True
                            self.trash = np.delete(self.trash, target_idx, axis=0)
                            self.clear_signals_near(robot.position)
                            continue
                elif len(distances):
                    nearest = np.min(distances)
                    if nearest <= self.vision_radius * 2:
                        self.broadcast_signal(self.trash[np.argmin(distances)])
                if np.linalg.norm(direction) == 0:
                    broadcast_goal = self.best_signal(robot.position)
                    if broadcast_goal is not None:
                        direction += broadcast_goal - robot.position
                    else:
                        direction += self.exploration_vector(robot.position)
                        direction += self.patrolling_vector(robot)
                        direction += self.rng.uniform(-1, 1, size=2) * 0.4

            neighbors = [
                other.position
                for other in self.robots
                if other is not robot
                and np.linalg.norm(other.position - robot.position) <= self.vision_radius
            ]
            if neighbors:
                centroid = np.mean(neighbors, axis=0)
                direction += self.cohesion_weight * (centroid - robot.position)
                direction += self.separation_force(robot.position, neighbors)

            direction += self.wall_avoidance(robot.position)
            direction += self.rng.normal(scale=self.jitter, size=2)
            direction += 0.2 * robot.velocity
            if np.linalg.norm(direction) > 0:
                direction = direction / np.linalg.norm(direction) * self.step_size

            robot.position += direction
            robot.position = np.clip(robot.position, [0, 0], self.world_size)
            robot.log_position()
            robot.velocity = direction
            self.update_coverage(robot.position)
        self.tick += 1

    def robot_positions(self) -> np.ndarray:
        return np.vstack([robot.position for robot in self.robots])

    def exploration_vector(self, position: np.ndarray) -> np.ndarray:
        if not self.coverage.size:
            return self.rng.uniform(-1, 1, size=2)
        directions = []
        for angle in np.linspace(0, 2 * np.pi, num=24, endpoint=False):
            directions.append([np.cos(angle), np.sin(angle)])
        directions = np.array(directions)
        best_dir = self.rng.uniform(-1, 1, size=2)
        lowest = float("inf")
        for d in directions:
            candidate = position + d * self.vision_radius * 1.2
            value = self.coverage_value(candidate)
            if value < lowest:
                lowest = value
                best_dir = d
        return best_dir / (np.linalg.norm(best_dir) + 1e-6)

    def coverage_value(self, position: np.ndarray) -> float:
        x_bins = np.linspace(0, self.world_size[0], self.coverage_shape[0])
        y_bins = np.linspace(0, self.world_size[1], self.coverage_shape[1])
        x_idx = np.clip(np.searchsorted(x_bins, position[0]) - 1, 0, self.coverage_shape[0] - 1)
        y_idx = np.clip(np.searchsorted(y_bins, position[1]) - 1, 0, self.coverage_shape[1] - 1)
        return self.coverage[x_idx, y_idx]

    def update_coverage(self, position: np.ndarray) -> None:
        x_bins = np.linspace(0, self.world_size[0], self.coverage_shape[0])
        y_bins = np.linspace(0, self.world_size[1], self.coverage_shape[1])
        x_idx = np.clip(np.searchsorted(x_bins, position[0]) - 1, 0, self.coverage_shape[0] - 1)
        y_idx = np.clip(np.searchsorted(y_bins, position[1]) - 1, 0, self.coverage_shape[1] - 1)
        self.coverage[x_idx, y_idx] += 2.0

    def broadcast_signal(self, position: np.ndarray) -> None:
        for signal in self.trash_signals:
            if np.linalg.norm(signal["pos"] - position) < self.vision_radius * 0.5:
                signal["strength"] = min(signal["strength"] + 0.4, 5.0)
                return
        self.trash_signals.append({"pos": position.copy(), "strength": 3.0})

    def decay_signals(self) -> None:
        updated = []
        for signal in self.trash_signals:
            signal["strength"] *= 0.985
            if signal["strength"] > 0.2:
                updated.append(signal)
        self.trash_signals = updated

    def best_signal(self, position: np.ndarray) -> np.ndarray | None:
        if not self.trash_signals:
            return None
        best_score = 0.0
        best_pos = None
        for signal in self.trash_signals:
            dist = np.linalg.norm(signal["pos"] - position)
            score = signal["strength"] / (dist + 1e-3)
            if score > best_score:
                best_score = score
                best_pos = signal["pos"]
        return best_pos

    def clear_signals_near(self, position: np.ndarray) -> None:
        self.trash_signals = [
            signal
            for signal in self.trash_signals
            if np.linalg.norm(signal["pos"] - position) > self.step_size * 2
        ]

    def patrolling_vector(self, robot: Robot) -> np.ndarray:
        angle = (self.tick * 0.03 + robot.phase) % (2 * np.pi)
        return np.array([np.cos(angle), np.sin(angle)])

    def should_pursue(self, robot: Robot, target_idx: int) -> bool:
        if not len(self.trash):
            return False
        target = self.trash[target_idx]
        my_dist = np.linalg.norm(target - robot.position)
        for other in self.robots:
            if other is robot or other.carrying:
                continue
            other_dist = np.linalg.norm(target - other.position)
            if (
                other_dist + 1e-3 < my_dist
                and other_dist <= self.vision_radius
            ):
                return False
        return True

    def separation_force(self, position: np.ndarray, neighbors: List[np.ndarray]) -> np.ndarray:
        repulse = np.zeros(2)
        min_dist = 5.0
        for neighbor in neighbors:
            diff = position - neighbor
            dist = np.linalg.norm(diff)
            if dist < 1e-6:
                continue
            if dist < min_dist:
                repulse += diff / dist * ((min_dist - dist) / min_dist)
        return repulse * 0.8

    def wall_avoidance(self, position: np.ndarray) -> np.ndarray:
        buffer = 8.0
        force = np.zeros(2)
        if position[0] < buffer:
            force[0] += (buffer - position[0]) / buffer
        if self.world_size[0] - position[0] < buffer:
            force[0] -= (buffer - (self.world_size[0] - position[0])) / buffer
        if position[1] < buffer:
            force[1] += (buffer - position[1]) / buffer
        if self.world_size[1] - position[1] < buffer:
            force[1] -= (buffer - (self.world_size[1] - position[1])) / buffer
        return force


def animate_simulation() -> None:
    sim = SwarmSimulation()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, sim.world_size[0])
    ax.set_ylim(0, sim.world_size[1])
    ax.set_title("Swarm Robots Collecting Water Garbage (Live)")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.grid(alpha=0.3)

    coverage_image = ax.imshow(
        sim.coverage.T,
        extent=(0, sim.world_size[0], 0, sim.world_size[1]),
        origin="lower",
        cmap="Greens",
        alpha=0.25,
        interpolation="bilinear",
    )
    robot_scatter = ax.scatter([], [], s=60, c="navy", label="Robots")
    trash_scatter = ax.scatter([], [], s=40, c="red", marker="x", label="Trash")
    drop_scatter = ax.scatter(
        sim.drop_off[0],
        sim.drop_off[1],
        s=140,
        c="gold",
        marker="s",
        edgecolors="black",
        linewidths=1.0,
        label="Drop-off barge",
    )
    trail_lines = [
        ax.plot([], [], linewidth=0.7, alpha=0.4, color="steelblue")[0]
        for _ in sim.robots
    ]
    status_text = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7),
    )
    ax.legend(loc="upper right")

    def init():
        robot_scatter.set_offsets(sim.robot_positions())
        trash_scatter.set_offsets(sim.trash)
        coverage_image.set_data(sim.coverage.T)
        for line in trail_lines:
            line.set_data([], [])
        status_text.set_text("")
        return [coverage_image, robot_scatter, trash_scatter, drop_scatter, status_text, *trail_lines]

    def update(_frame):
        sim.step()
        robot_scatter.set_offsets(sim.robot_positions())
        colors = ["darkorange" if robot.carrying else "navy" for robot in sim.robots]
        robot_scatter.set_color(colors)
        if len(sim.trash):
            trash_scatter.set_offsets(sim.trash)
            trash_scatter.set_visible(True)
        else:
            trash_scatter.set_offsets(np.empty((0, 2)))
            trash_scatter.set_visible(False)
        coverage_image.set_data(sim.coverage.T)
        for line, robot in zip(trail_lines, sim.robots):
            trail = np.asarray(robot.trail)
            line.set_data(trail[:, 0], trail[:, 1])
        status_text.set_text(
            "Delivered: {} / {}\nCarrying: {}\nRemaining: {}\nSignals: {}".format(
                sim.collected_total,
                sim.trash_total,
                sum(r.carrying for r in sim.robots),
                len(sim.trash),
                len(sim.trash_signals),
            )
        )
        return [coverage_image, robot_scatter, trash_scatter, drop_scatter, status_text, *trail_lines]

    anim = FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=800,
        interval=60,
        blit=True,
        repeat=False,
    )
    plt.tight_layout()
    plt.show()
    return anim


if __name__ == "__main__":
    animate_simulation()


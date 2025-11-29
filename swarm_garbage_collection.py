"""
Demonstration of a simple swarm-based garbage collection scenario.

Robots coordinate through a minimalist flocking heuristic:
    1. Move toward the closest visible garbage item (if any).
    2. Mild cohesion toward nearby robots to stay loosely grouped.
    3. Random exploratory jitter to avoid deadlocks.

The simulation runs for a fixed number of steps and plots:
    - Robot start positions.
    - Robot trails (paths taken).
    - Collected vs. remaining garbage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Robot:
    position: np.ndarray
    trail: List[Tuple[float, float]] = field(default_factory=list)

    def log_position(self) -> None:
        self.trail.append(tuple(self.position))


def initialize_environment(
    n_robots: int,
    n_trash: int,
    world_size: Tuple[int, int],
    seed: int = 7,
) -> Tuple[List[Robot], np.ndarray]:
    rng = np.random.default_rng(seed)
    robots = [
        Robot(position=rng.uniform([0, 0], world_size, size=2))
        for _ in range(n_robots)
    ]
    for robot in robots:
        robot.log_position()
    trash = rng.uniform([0, 0], world_size, size=(n_trash, 2))
    return robots, trash


def run_simulation(
    robots: List[Robot],
    trash: np.ndarray,
    steps: int = 200,
    vision_radius: float = 15.0,
    step_size: float = 1.2,
    cohesion_weight: float = 0.05,
    jitter: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    trash_remaining = trash.copy()
    collected = []

    for _ in range(steps):
        for robot in robots:
            direction = np.zeros(2)
            distances = np.linalg.norm(trash_remaining - robot.position, axis=1)
            if len(distances) and distances.min() <= vision_radius:
                target_idx = np.argmin(distances)
                direction += trash_remaining[target_idx] - robot.position

                if distances[target_idx] <= step_size:
                    collected.append(trash_remaining[target_idx])
                    trash_remaining = np.delete(trash_remaining, target_idx, axis=0)
                    continue
            else:
                direction += rng.uniform(-1, 1, size=2)

            neighbors = [
                other.position
                for other in robots
                if other is not robot
                and np.linalg.norm(other.position - robot.position) <= vision_radius
            ]
            if neighbors:
                centroid = np.mean(neighbors, axis=0)
                direction += cohesion_weight * (centroid - robot.position)

            direction += rng.normal(scale=jitter, size=2)
            if np.linalg.norm(direction) > 0:
                direction = direction / np.linalg.norm(direction) * step_size

            robot.position += direction
            robot.log_position()
    return np.array(collected), trash_remaining


def plot_results(
    robots: List[Robot],
    collected: np.ndarray,
    remaining: np.ndarray,
    world_size: Tuple[int, int],
) -> None:
    plt.figure(figsize=(10, 6))
    for robot in robots:
        trail = np.asarray(robot.trail)
        plt.plot(trail[:, 0], trail[:, 1], linewidth=0.8, alpha=0.6)
        plt.scatter(trail[0, 0], trail[0, 1], color="blue", s=30, marker="^")
        plt.scatter(trail[-1, 0], trail[-1, 1], color="navy", s=20, marker="o")

    if len(collected):
        plt.scatter(collected[:, 0], collected[:, 1], color="green", s=40, label="Collected")
    if len(remaining):
        plt.scatter(remaining[:, 0], remaining[:, 1], color="red", s=40, label="Remaining")

    plt.xlim(0, world_size[0])
    plt.ylim(0, world_size[1])
    plt.title("Swarm Robots Collecting Water Garbage")
    plt.xlabel("X position (m)")
    plt.ylabel("Y position (m)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def main() -> None:
    world_size = (100, 60)
    robots, trash = initialize_environment(n_robots=12, n_trash=25, world_size=world_size)
    collected, remaining = run_simulation(robots, trash, steps=250)
    plot_results(robots, collected, remaining, world_size)


if __name__ == "__main__":
    main()


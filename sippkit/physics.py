"""Small simulators for the robotics hour.

Cart-pole and pendulum use Gymnasium's physics, which is the same toy world
most controls classes start from. We draw the frames ourselves, so the
notebooks do not need a game window. The arm is a two-link planar arm: the
kind of trigonometry an EE student already trusts.
"""

from __future__ import annotations

import math

import numpy as np

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover - robotics notebook explains the install
    gym = None


def _require_gym():
    if gym is None:
        raise ImportError("Install gymnasium to run the cart-pole and pendulum demos.")
    return gym


def rollout_cartpole(policy, seed: int = 0, max_steps: int = 200):
    """Run one episode. ``policy`` maps an observation to 0 or 1."""
    gym = _require_gym()
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    observations = [np.asarray(obs, dtype=float).copy()]
    actions = []
    total = 0.0
    for _ in range(max_steps):
        action = int(policy(obs))
        obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(np.asarray(obs, dtype=float).copy())
        actions.append(action)
        total += float(reward)
        if terminated or truncated:
            break
    env.close()
    return observations, actions, total


def cartpole_pd(obs, gains=(1.0, 1.0, 15.0, 3.0)) -> int:
    """Push the cart so the pole stands up. Four numbers, one decision.

    Observation is ``[position, velocity, pole angle, angular velocity]``.
    Angle is zero when the pole is straight up.
    """
    tilt = float(np.dot(gains, obs))
    return 1 if tilt > 0 else 0


def random_cartpole(obs, rng=None) -> int:
    rng = rng or np.random.default_rng(0)
    return int(rng.integers(0, 2))


def hillclimb_cartpole(generations: int = 10, population: int = 16, seed: int = 0):
    """Guess-and-check for the four gains. Keep a guess only if the pole lasts longer.

    The pole starts leaned over, and each guess is only a small nudge of the
    last one, so the score climbs across generations instead of jumping to the
    ceiling on the first lucky draw.
    Returns ``(best_gains, scores_by_generation)``.
    """
    gym = _require_gym()
    rng = np.random.default_rng(seed)

    def score(candidate) -> float:
        """How many steps the pole stays up, from a real lean. 120 is the cap."""
        horizon = 120
        totals = []
        for seed_i, angle in ((0, 0.10), (1, 0.18)):
            env = gym.make("CartPole-v1")
            env.reset(seed=seed_i)
            env.unwrapped.state = np.array([0.0, 0.0, angle, 0.0])
            obs = np.array(env.unwrapped.state, dtype=np.float32)
            total = 0.0
            for _ in range(horizon):
                obs, reward, terminated, truncated, _ = env.step(int(cartpole_pd(obs, candidate)))
                total += float(reward)
                if terminated or truncated:
                    break
            env.close()
            totals.append(total)
        return float(np.mean(totals))

    gains = np.zeros(4)
    best = score(gains)
    history = [best]
    # Bounded nudges. A single draw cannot invent a finished controller.
    spread = np.array([0.05, 0.05, 0.04, 0.04])
    for _generation in range(generations):
        for _ in range(population):
            trial = gains + rng.uniform(-1, 1, size=4) * spread
            trial_score = score(trial)
            if trial_score > best:
                gains, best = trial, trial_score
        history.append(best)
    return gains, np.asarray(history)


def rollout_cartpole_mass(policy=None, masspole: float = 0.1, seed: int = 0, max_steps: int = 400, start_angle: float = 0.18):
    """Same controller, a heavier or lighter pole. Angle 0 is upright."""
    policy = cartpole_pd if policy is None else policy
    gym = _require_gym()
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    plant = env.unwrapped
    plant.masspole = float(masspole)
    plant.total_mass = plant.masscart + plant.masspole
    plant.polemass_length = plant.masspole * plant.length
    plant.state = np.array([0.0, 0.0, start_angle, 0.0])
    obs = np.array(plant.state, dtype=np.float32)
    observations = [np.asarray(obs, dtype=float).copy()]
    actions = []
    total = 0.0
    for _ in range(max_steps):
        action = int(policy(obs))
        obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(np.asarray(obs, dtype=float).copy())
        actions.append(action)
        total += float(reward)
        if terminated or truncated:
            break
    env.close()
    return observations, actions, total


def mass_sweep(masses=None, max_steps: int = 400):
    """Steps survived by the hand-tuned gains as the pole gets heavier."""
    if masses is None:
        masses = np.array([0.1, 0.5, 1.0, 2.0, 3.2, 4.0, 4.4, 4.5, 4.6, 5.0, 6.0, 8.0])
    steps = [rollout_cartpole_mass(masspole=float(mass), max_steps=max_steps)[2] for mass in masses]
    return np.asarray(masses, dtype=float), np.asarray(steps, dtype=float)


def cartpole_drawing(obs, action: int | None = None, title: str = ""):
    """Return line segments for a cart and a pole. Angle 0 is upright."""
    x, _, theta, _ = [float(v) for v in obs]
    x = float(np.clip(x, -2.4, 2.4))
    pole = 1.0
    tip = (x + pole * math.sin(theta), pole * math.cos(theta))
    cart_w, cart_h = 0.45, 0.18
    cart = (
        x - cart_w / 2,
        x + cart_w / 2,
        cart_h,
    )
    return {"x": x, "tip": tip, "cart": cart, "action": action, "title": title}


def rollout_pendulum(policy, seed: int = 0, steps: int = 180, reset_angle: float = math.pi):
    """Swing the pendulum. Angle 0 is upright, pi is hanging down."""
    gym = _require_gym()
    env = gym.make("Pendulum-v1")
    obs, _ = env.reset(seed=seed)
    # Start from a known pose so the GIF tells a clear story.
    env.unwrapped.state = np.array([reset_angle, 0.0], dtype=np.float64)
    obs = env.unwrapped._get_obs()
    states = [np.array(env.unwrapped.state, dtype=float).copy()]
    total = 0.0
    for _ in range(steps):
        action = np.array([policy(env.unwrapped.state)], dtype=np.float32)
        obs, reward, _, _, _ = env.step(action)
        states.append(np.array(env.unwrapped.state, dtype=float).copy())
        total += float(reward)
    env.close()
    return states, total


def pendulum_swingup(state) -> float:
    """Pump when the pendulum is low, then hold it with a gentle PD near the top."""
    theta, theta_dot = float(state[0]), float(state[1])
    # Wrap so 0 is upright and the bottom is ±pi.
    wrapped = (theta + math.pi) % (2 * math.pi) - math.pi
    if abs(wrapped) < 0.45:
        torque = -8.0 * wrapped - 1.6 * theta_dot
    else:
        # Add energy: push in the direction it is already moving.
        torque = 2.0 * math.copysign(1.0, theta_dot if abs(theta_dot) > 0.15 else wrapped)
    return float(np.clip(torque, -2.0, 2.0))


def pendulum_hold_only(state) -> float:
    """A PD controller that only works when you start near the top."""
    theta, theta_dot = float(state[0]), float(state[1])
    wrapped = (theta + math.pi) % (2 * math.pi) - math.pi
    return float(np.clip(-8.0 * wrapped - 1.6 * theta_dot, -2.0, 2.0))


def arm_ik(x: float, y: float, l1: float = 1.0, l2: float = 0.85):
    """Elbow-up inverse kinematics for a two-link arm. Trig, not magic."""
    reach = l1 + l2
    r = math.hypot(x, y)
    r = min(r, reach * 0.98)
    # Scale onto the reachable circle if the bin is too far.
    if math.hypot(x, y) > 1e-8 and r < math.hypot(x, y):
        scale = r / math.hypot(x, y)
        x, y = x * scale, y * scale
    c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    c2 = float(np.clip(c2, -1.0, 1.0))
    s2 = math.sqrt(max(0.0, 1.0 - c2 * c2))
    q2 = math.atan2(-s2, c2)  # elbow up, so the arm clears the belt
    q1 = math.atan2(y, x) - math.atan2(l2 * math.sin(q2), l1 + l2 * c2)
    return q1, q2


def arm_fk(q1: float, q2: float, l1: float = 1.0, l2: float = 0.85):
    elbow = (l1 * math.cos(q1), l1 * math.sin(q1))
    tip = (elbow[0] + l2 * math.cos(q1 + q2), elbow[1] + l2 * math.sin(q1 + q2))
    return elbow, tip


def arm_reach(target, steps: int = 50, kp: float = 18.0, kd: float = 4.0):
    """PD joint control toward the inverse-kinematics pose. Returns joint history."""
    q1_goal, q2_goal = arm_ik(*target)
    q = np.array([0.4, -0.8], dtype=float)
    qd = np.zeros(2)
    goal = np.array([q1_goal, q2_goal])
    history = [q.copy()]
    dt = 0.04
    for _ in range(steps):
        torque = kp * (goal - q) - kd * qd
        qd = qd + torque * dt
        q = q + qd * dt
        history.append(q.copy())
    return history, goal


def imitate_arm(targets: np.ndarray, k: int = 3):
    """Behavior cloning with neighbors: copy the demonstration that looked closest.

    Each demonstration is the joint pose our PD controller used for that bin.
    Returns a function ``(current_q, target) -> next_q``.
    """
    demos_q = []
    demos_next = []
    demos_target = []
    for target in targets:
        history, _ = arm_reach(target, steps=40)
        for prev, nxt in zip(history[:-1], history[1:]):
            demos_q.append(prev)
            demos_next.append(nxt)
            demos_target.append(target)
    demos_q = np.asarray(demos_q)
    demos_next = np.asarray(demos_next)
    demos_target = np.asarray(demos_target)

    def policy(q, target):
        query = np.concatenate([np.asarray(q, dtype=float), np.asarray(target, dtype=float)])
        bank = np.concatenate([demos_q, demos_target], axis=1)
        dist = np.linalg.norm(bank - query, axis=1)
        choose = np.argpartition(dist, k)[:k]
        return demos_next[choose].mean(axis=0)

    return policy

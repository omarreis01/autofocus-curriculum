import numpy as np

from .schedule import Schedule


class RewardScaler:
    # Graves 2017 Eq. 2: map a raw reward to [-1, 1] by the 20th/80th percentiles of recent raw rewards.
    def __init__(self, window):
        self.buf = np.zeros(window)
        self.n = 0

    def __call__(self, raw):
        hist = self.buf[: min(self.n, len(self.buf))]
        r = 0.0
        if len(hist):
            lo, hi = np.percentile(hist, [20, 80])
            if hi > lo:
                r = float(np.clip(2 * (raw - lo) / (hi - lo) - 1, -1, 1))
        self.buf[self.n % len(self.buf)] = raw
        self.n += 1
        return r


class Exp3S:
    # Graves 2017 Eq. 1 with beta = 0; log-weights keep it stable over long runs.
    def __init__(self, n_arms, eta, eps, alpha, seed, importance=True):
        self.w = np.zeros(n_arms)
        self.importance = importance
        self.eta, self.eps, self.alpha = eta, eps, alpha
        self.t = 0
        self.rng = np.random.default_rng(seed)

    def probs(self):
        e = np.exp(self.w - self.w.max())
        return (1 - self.eps) * e / e.sum() + self.eps / len(self.w)

    def sample(self):
        return int(self.rng.choice(len(self.w), p=self.probs()))

    def update(self, arm, r):
        self.t += 1
        n = len(self.w)
        alpha = 1 / self.t if self.alpha is None else self.alpha
        v = self.w.copy()
        v[arm] += self.eta * r / (self.probs()[arm] if self.importance else 1.0)
        e = np.exp(v - v.max())
        w = np.log((1 - alpha) * e + alpha / (n - 1) * (e.sum() - e))
        self.w = w - w.max()

    def update_multi(self, arm_rewards, batch_size):
        # Full/semi-bandit Fixed-Share update when a batch contains multiple arms simultaneously.
        # Each arm present in the batch appears with prob q_a = 1 - (1 - p_a)^B; dividing by q_a
        # keeps E[delta w_a] = eta * r_a (matching single-arm Exp3.S) while eliminating single-arm variance.
        self.t += 1
        n = len(self.w)
        alpha = 1 / self.t if self.alpha is None else self.alpha
        p = self.probs()
        v = self.w.copy()
        for arm, r in arm_rewards.items():
            q = 1.0 - (1.0 - p[arm]) ** batch_size if self.importance else 1.0
            v[arm] += self.eta * r / max(q, 1e-8)
        e = np.exp(v - v.max())
        w = np.log((1 - alpha) * e + alpha / (n - 1) * (e.sum() - e))
        self.w = w - w.max()


class Teacher(Schedule):
    def __init__(self, n_arms, total, signal="pg", eta=0.01, eps=0.05, alpha=None, reward_window=1000, seed=0,
                 importance=True):
        if signal not in ("pg", "spg", "rpg", "rspg", "tpg", "rtpg"):
            raise ValueError(f"unknown signal: {signal}")
        self.signal = signal
        self.wants_loss_after = signal in ("pg", "rpg")
        self.wants_fresh_batch = signal in ("spg", "rspg")
        self.wants_clean_batch = signal in ("tpg", "rtpg")
        self.bandit = Exp3S(n_arms, eta, eps, alpha, seed, importance)
        self.scaler = RewardScaler(reward_window)
        self.rewards = np.zeros(total, dtype=np.float32)
        self.probs = np.zeros((total, n_arms), dtype=np.float32)

    def next_arm(self, step):
        self.probs[step] = self.bandit.probs()
        return self.bandit.sample()

    def update(self, arm, info):
        if self.wants_loss_after:
            before, after = info["loss"], info["loss_after"]
        elif self.wants_fresh_batch:
            before, after = info["fresh_before"], info["fresh_after"]
        else:
            before, after = info["clean_before"], info["clean_after"]
        gain = before - after
        if self.signal in ("rpg", "rspg", "rtpg"):  # relative progress: removes the loss-level scale
            gain = gain / before
        raw = gain.item()  # the only per-step GPU sync
        self.rewards[info["step"]] = raw
        self.bandit.update(arm, self.scaler(raw))

    def state_dict(self):
        b, s = self.bandit, self.scaler
        return {"w": b.w.copy(), "t": b.t, "rng": b.rng.bit_generator.state, "buf": s.buf.copy(), "n": s.n,
                "rewards": self.rewards.copy(), "probs": self.probs.copy()}

    def load_state_dict(self, st):
        b, s = self.bandit, self.scaler
        b.w, b.t, b.rng.bit_generator.state = st["w"].copy(), st["t"], st["rng"]
        s.buf, s.n = st["buf"].copy(), st["n"]
        self.rewards, self.probs = st["rewards"].copy(), st["probs"].copy()

    def save(self, out_dir):
        np.savez(out_dir / "teacher.npz", rewards=self.rewards, probs=self.probs)


class PerImageTeacher(Schedule):
    # Samples one arm per image from Exp3.S probs so every batch mixes degradations (preventing BN
    # contrast cancellation) and updates each present arm from its mean per-example learning progress.
    per_image = True
    wants_per_example_loss = True

    def __init__(self, n_arms, total, batch_size, signal="pg", eta=0.01, eps=0.05, alpha=None, reward_window=1000,
                 seed=0, importance=True):
        if signal not in ("pg", "rpg"):
            raise ValueError(f"unknown per-image signal: {signal}")
        self.n_arms, self.batch_size, self.signal = n_arms, batch_size, signal
        self.bandit = Exp3S(n_arms, eta, eps, alpha, seed, importance)
        # Scale window by n_arms so the percentile horizon spans the same number of training steps.
        self.scaler = RewardScaler(reward_window * n_arms)
        self.rewards = np.full((total, n_arms), np.nan, dtype=np.float32)
        self.probs = np.zeros((total, n_arms), dtype=np.float32)
        self.arm_counts = np.zeros((total, n_arms), dtype=np.int32)
        self._last_arms = None

    def next_arm(self, step):
        p = self.bandit.probs()
        self.probs[step] = p
        self._last_arms = self.bandit.rng.choice(self.n_arms, size=self.batch_size, p=p)
        self.arm_counts[step] = np.bincount(self._last_arms, minlength=self.n_arms)
        return int(self._last_arms[0])

    def image_arms(self, step):
        return self._last_arms

    def update(self, arm, info):
        step = info["step"]
        ids = self._last_arms
        before = info["loss_per_ex"].detach().cpu().numpy()
        after = info["loss_after_per_ex"].detach().cpu().numpy()
        raw_map = {}
        for a in np.unique(ids).tolist():
            m = ids == a
            b_mean = float(before[m].mean())
            a_mean = float(after[m].mean())
            gain = b_mean - a_mean
            if self.signal == "rpg":
                gain = gain / max(b_mean, 1e-8)
            raw_map[a] = gain
            self.rewards[step, a] = gain
        # Scale all present arms symmetrically against the current history before appending to buffer.
        hist = self.scaler.buf[: min(self.scaler.n, len(self.scaler.buf))]
        lo, hi = np.percentile(hist, [20, 80]) if len(hist) else (0.0, 0.0)
        scaled = {}
        for a, raw in raw_map.items():
            r = float(np.clip(2 * (raw - lo) / (hi - lo) - 1, -1, 1)) if hi > lo else 0.0
            scaled[a] = r
        for a in sorted(raw_map):
            self.scaler.buf[self.scaler.n % len(self.scaler.buf)] = raw_map[a]
            self.scaler.n += 1
        self.bandit.update_multi(scaled, self.batch_size)

    def state_dict(self):
        b, s = self.bandit, self.scaler
        return {"w": b.w.copy(), "t": b.t, "rng": b.rng.bit_generator.state, "buf": s.buf.copy(), "n": s.n,
                "rewards": self.rewards.copy(), "probs": self.probs.copy(), "arm_counts": self.arm_counts.copy()}

    def load_state_dict(self, st):
        b, s = self.bandit, self.scaler
        b.w, b.t, b.rng.bit_generator.state = st["w"].copy(), st["t"], st["rng"]
        s.buf, s.n = st["buf"].copy(), st["n"]
        self.rewards = st["rewards"].copy()
        self.probs = st["probs"].copy()
        self.arm_counts = st["arm_counts"].copy()

    def save(self, out_dir):
        np.savez(out_dir / "teacher.npz", rewards=self.rewards, probs=self.probs, arm_counts=self.arm_counts)

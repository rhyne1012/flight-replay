"""Write synthetic pursuit games of several kinds as ACMI files, with a scene file each:
a corpus for judging camera direction on games unlike each other.

Each aircraft is a point mass that flies where its behaviour points it:
lift up to a load limit, banked towards the turn, rolling at a limited
rate, with gravity, so level turns bank, a pull up becomes a loop and an
aircraft that follows another cuts inside its turn. Made-up numbers only.

Kinds (``--kind``, default all):

  headon      pass nose to nose, then one chases the other round a turn
  follow      start behind; the aircraft ahead turns, the one behind follows and closes
  weave       side by side, both reversing their turns every few seconds
  circle      after a head-on pass both turn: one-circle or two-circle (by seed)
  vertical    the aircraft ahead pulls into a loop, the one behind follows it round
  separation  pass, both extend far apart, turn back and pass again
  early_end   as headon, but the data of the aircraft ahead stops at 60 % of the game
  short       a 4 s chase from behind
  close_pass  a pass a few metres apart, then a quick reversal to behind the other
  swap        roles swap quickly: whoever is behind changes every 1.5 to 2 s

Variants of each (``--variants``): the same game turned about the vertical,
mirrored east-west, written at 10, 20 or 30 Hz, with heading noise, uneven
timestamps or missing samples, so that a director can be checked for
depending on the compass direction or the data rate. Run from the
repository root:

    uv run python scripts/make_games.py OUT_DIR [--kind headon,follow] [--seeds 3] [--variants]
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EARTH_RADIUS_M = 6_371_008.8  # the scene's sphere (scene/frames.py)
LAT0, LON0 = 24.0, 121.0  # a made-up reference point over the sea
G = 9.80665
DT = 0.01  # integration step, seconds
GRAVITY = np.array([0.0, 0.0, G])  # NED: down
UPWARD = np.array([0.0, 0.0, -1.0])
KINDS = ("headon", "follow", "weave", "circle", "vertical", "separation", "early_end",
         "short", "close_pass", "swap")  # fmt: skip


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    k = _unit(axis)
    return (
        v * math.cos(angle) + np.cross(k, v) * math.sin(angle) + k * (k @ v) * (1 - math.cos(angle))
    )


@dataclass
class Craft:
    pos: np.ndarray  # NED, metres (down = -height)
    vel_dir: np.ndarray  # unit
    speed: float
    lift_dir: np.ndarray = field(default_factory=lambda: UPWARD.copy())  # unit, across vel_dir
    max_g: float = 4.0
    roll_rate: float = math.radians(180)
    gain: float = 2.0  # turn rate per radian of pointing error, 1/s

    @property
    def vel(self) -> np.ndarray:
        return self.vel_dir * self.speed

    def step(self, want: np.ndarray, speed: float) -> None:
        """Fly towards direction ``want`` (unit) at about ``speed``."""
        x = self.vel_dir
        across = want - (want @ x) * x
        angle = math.acos(float(np.clip(want @ x, -1.0, 1.0)))
        turn = np.zeros(3) if np.linalg.norm(across) < 1e-9 else _unit(across)
        if np.linalg.norm(across) < 1e-9 and want @ x < 0:  # straight behind: pull up
            turn = _unit(UPWARD - (UPWARD @ x) * x)
        accel = self.speed * self.gain * angle * turn  # wanted, across the path
        g_across = GRAVITY - (GRAVITY @ x) * x
        lift = accel - g_across  # what the wing must give, across the path
        n = np.linalg.norm(lift)
        if n > self.max_g * G:
            lift *= self.max_g * G / n
            n = self.max_g * G
        if n > 0.05 * G:  # roll the lift towards where it is needed, at the roll rate
            ld = self.lift_dir - (self.lift_dir @ x) * x
            ld = _unit(ld) if np.linalg.norm(ld) > 1e-6 else _unit(UPWARD - (UPWARD @ x) * x)
            target = _unit(lift)
            ang = math.acos(float(np.clip(ld @ target, -1.0, 1.0)))
            step = min(ang, self.roll_rate * DT)
            axis = np.cross(ld, target)
            if np.linalg.norm(axis) < 1e-9:
                axis = x
            self.lift_dir = _rotate(ld, axis, step) if ang > 1e-9 else target
            n_used = n * max(math.cos(ang - step), 0.0)
        else:
            n_used = n
        a = n_used * self.lift_dir + g_across
        self.vel_dir = _unit(x + a / self.speed * DT)
        self.lift_dir = _unit(self.lift_dir - (self.lift_dir @ self.vel_dir) * self.vel_dir)
        self.speed += float(np.clip(speed - self.speed, -3.0 * DT, 2.0 * DT))
        self.pos = self.pos + self.vel_dir * self.speed * DT

    def attitude(self) -> tuple[float, float, float]:
        """Roll, pitch, heading in degrees (body x along the path, z opposite the lift)."""
        x = self.vel_dir
        z = -self.lift_dir
        y = np.cross(z, x)
        pitch = math.degrees(math.asin(float(np.clip(-x[2], -1.0, 1.0))))
        heading = math.degrees(math.atan2(x[1], x[0])) % 360
        roll = math.degrees(math.atan2(y[2], z[2]))
        return roll, pitch, heading


def heading_dir(deg: float, climb_deg: float = 0.0) -> np.ndarray:
    h, c = math.radians(deg), math.radians(climb_deg)
    return np.array([math.cos(h) * math.cos(c), math.sin(h) * math.cos(c), -math.sin(c)])


def turning(c: Craft, rate_dps: float, climb_deg: float = 0.0) -> np.ndarray:
    """Where to point for a turn at about ``rate_dps`` (+: right, clockwise from above)."""
    hdg = math.degrees(math.atan2(c.vel_dir[1], c.vel_dir[0]))
    return heading_dir(hdg + rate_dps / c.gain, climb_deg)


def toward(c: Craft, other: Craft, rate_dps: float) -> np.ndarray:
    """A level turn at ``rate_dps`` to the side the other aircraft is on."""
    to = other.pos - c.pos
    side = 1.0 if c.vel_dir[0] * to[1] - c.vel_dir[1] * to[0] >= 0 else -1.0
    return turning(c, side * rate_dps)


def towards(c: Craft, other: Craft, ahead_s: float) -> np.ndarray:
    """The direction from ``c`` to where ``other`` will be in ``ahead_s``
    seconds (0: where it is now; below 0: where it was)."""
    return _unit(other.pos + other.vel * ahead_s - c.pos)


def keeping(c: Craft, other: Craft, range_m: float, base: float) -> float:
    """A speed that closes to about ``range_m`` from ``other``."""
    gap = float(np.linalg.norm(other.pos - c.pos)) - range_m
    return float(np.clip(other.speed + 0.4 * gap, base - 6.0, base + 6.0))


def away_from_ground(c: Craft, want: np.ndarray, floor: float = 50.0) -> np.ndarray:
    """Pull out of a dive in time: the lower and steeper, the more upwards."""
    h = -c.pos[2]
    sink = max(float(c.vel_dir[2]), 0.0) * c.speed  # m/s down
    margin = h - floor - 1.5 * sink
    if margin < 0:
        want = _unit(want + min(-margin / 5.0, 20.0) * UPWARD)
    return want


def simulate(kind: str, seed: int) -> tuple[np.ndarray, dict[str, np.ndarray], float | None]:
    """Times, rows (north, east, height, roll, pitch, heading) per aircraft and
    the time the data of the aircraft ahead stops (or None)."""
    rng = np.random.default_rng(seed)
    alt = 120.0 + rng.uniform(-20, 20)
    side = rng.choice([-1.0, 1.0])  # which way the aircraft ahead turns
    v = 20.0 + rng.uniform(-2, 2)
    seconds = {"short": 4.0, "circle": 20.0, "separation": 22.0, "vertical": 14.0}.get(kind, 16.0)
    seconds += rng.uniform(-1, 1) if kind != "short" else 0.0
    stop = None
    if kind in ("headon", "early_end", "circle", "separation"):
        gap = rng.uniform(180, 260)
        off = rng.uniform(5, 15)
        a = Craft(np.array([-gap / 2, 0.0, -alt]), heading_dir(0), v + 2)
        b = Craft(np.array([gap / 2, off, -alt - rng.uniform(0, 15)]), heading_dir(180), v)
    elif kind == "close_pass":
        a = Craft(np.array([-90.0, 0.0, -alt]), heading_dir(0), v + 2)
        b = Craft(np.array([90.0, rng.uniform(2, 4), -alt]), heading_dir(180), v)
    elif kind == "weave" or kind == "swap":
        a = Craft(np.array([0.0, -25.0, -alt]), heading_dir(20), v)
        b = Craft(np.array([5.0, 25.0, -alt]), heading_dir(-20), v)
    else:  # follow, vertical, short
        dist = rng.uniform(45, 70)
        a = Craft(np.array([-dist, rng.uniform(-10, 10), -alt]), heading_dir(0), v + 2)
        b = Craft(np.array([0.0, 0.0, -alt]), heading_dir(0), v)
    a.max_g, b.max_g = 4.5, 4.0
    period = rng.uniform(2.0, 3.0) if kind == "weave" else rng.uniform(1.5, 2.0)
    if kind == "early_end":
        stop = 0.6 * seconds
    back = 6.0 + rng.uniform(0, 2)  # separation: when they turn back
    t = np.arange(0.0, seconds + 1e-9, DT)
    rows: dict[str, list] = {"101": [], "102": []}
    passed = False
    for tk in t:
        ab = b.pos - a.pos
        if not passed and ab @ a.vel_dir < 0:
            passed = True
        # the aircraft ahead, B
        if kind in ("headon", "early_end", "close_pass"):
            wb = turning(b, side * 30.0) if passed or tk > 4.0 else heading_dir(180)
        elif kind == "follow" or kind == "short":
            wb = turning(b, side * (25.0 if tk > 1.0 else 0.0))
        elif kind == "weave" or kind == "swap":
            k = int(tk // period)
            wb = (toward(b, a, 45.0) if kind == "weave" else
                  turning(b, (-1 if k % 2 == 0 else 1) * 70.0))  # fmt: skip
            if kind == "swap" and k % 2 == 1:
                wb = towards(b, a, 0.3)
        elif kind == "circle":
            wb = turning(b, side * 32.0) if passed else heading_dir(180)
        elif kind == "vertical":
            wb = (_rotate(b.vel_dir, np.cross(b.vel_dir, b.lift_dir), math.radians(40))
                  if 1.5 < tk < 9.0 else turning(b, side * 20.0))  # fmt: skip
        else:  # separation
            wb = heading_dir(180) if tk < back else (towards(b, a, 0.0) if tk > back + 4 else
                                                   turning(b, side * 45.0))  # fmt: skip
        # the aircraft behind, A
        if kind in ("headon", "early_end", "follow", "short", "vertical"):
            wa = (
                towards(a, b, 0.25)
                if (passed or kind in ("follow", "short", "vertical"))
                else heading_dir(0)
            )
            sa = keeping(a, b, 30.0, v + 2)
        elif kind == "close_pass":
            wa = towards(a, b, 0.2) if passed else heading_dir(0)
            a.max_g = 5.5
            sa = keeping(a, b, 28.0, v + 2)
        elif kind == "weave" or kind == "swap":
            k = int(tk // period)
            wa = (toward(a, b, 45.0) if kind == "weave" else
                  turning(a, (1 if k % 2 == 0 else -1) * 70.0))  # fmt: skip
            if kind == "swap" and k % 2 == 0:
                wa = towards(a, b, 0.3)
            sa = v
        elif kind == "circle":
            one = seed % 2 == 0  # one-circle: both turn the same way seen from each
            wa = turning(a, (side if one else -side) * 36.0) if passed else heading_dir(0)
            if passed and tk > seconds * 0.6:
                wa = towards(a, b, 0.3)
            sa = v + 2
        else:  # separation
            wa = heading_dir(0) if tk < back + 0.5 else (towards(a, b, 0.0) if tk > back + 4.5 else
                                                        turning(a, -side * 45.0))  # fmt: skip
            sa = v + 2
        sb = v if kind not in ("separation",) else v + 1
        wa, wb = away_from_ground(a, wa), away_from_ground(b, wb)
        for key, c in (("101", a), ("102", b)):
            if round(tk / DT) % 5 == 0:  # keep 20 Hz rows; written at the chosen rate later
                rows[key].append((tk, c.pos[0], c.pos[1], -c.pos[2], *c.attitude()))
        a.step(wa, sa)
        b.step(wb, sb)
    out = {k: np.array(r) for k, r in rows.items()}
    return out["101"][:, 0], {k: r[:, 1:] for k, r in out.items()}, stop


@dataclass(frozen=True)
class Variant:
    name: str = "base"
    turn_deg: float = 0.0
    mirror: bool = False
    rate_hz: float = 20.0
    heading_noise_deg: float = 0.0
    jitter_s: float = 0.0
    drop: float = 0.0  # share of samples left out


VARIANTS = (
    Variant(),
    Variant("turned", turn_deg=117.0),
    Variant("mirrored", mirror=True),
    Variant("10hz", rate_hz=10.0),
    Variant("30hz", rate_hz=30.0),
    Variant("noisy", heading_noise_deg=3.0),
    Variant("uneven", jitter_s=0.015),
    Variant("gaps", drop=0.1),
)


def _apply(t: np.ndarray, rows: dict[str, np.ndarray], var: Variant, seed: int):
    rng = np.random.default_rng(seed + 1000)
    step = 1.0 / var.rate_hz
    tt = np.arange(0.0, t[-1] + 1e-9, step)
    if var.jitter_s:
        tt = np.sort(np.clip(tt + rng.uniform(-var.jitter_s, var.jitter_s, len(tt)), 0, t[-1]))
        tt[0] = 0.0
    keep = np.ones(len(tt), bool)
    if var.drop:
        keep[1:-1] = rng.uniform(size=len(tt) - 2) > var.drop
    tt = tt[keep]
    out = {}
    c, s = math.cos(math.radians(var.turn_deg)), math.sin(math.radians(var.turn_deg))
    for key, r in rows.items():
        n = np.interp(tt, t, r[:, 0])
        e = np.interp(tt, t, r[:, 1])
        h = np.interp(tt, t, r[:, 2])
        roll = np.interp(tt, t, r[:, 3])
        pitch = np.interp(tt, t, r[:, 4])
        hdg = np.degrees(np.interp(tt, t, np.unwrap(np.radians(r[:, 5]))))
        n, e = c * n - s * e, s * n + c * e
        hdg = hdg + var.turn_deg
        if var.mirror:
            e, hdg, roll = -e, -hdg, -roll
        if var.heading_noise_deg:
            hdg = hdg + rng.normal(0, var.heading_noise_deg, len(tt))
        out[key] = np.stack([n, e, h, roll, pitch, hdg % 360], axis=1)
    return tt, out


def write_acmi(path: Path, t: np.ndarray, rows: dict[str, np.ndarray], title: str,
               stop: float | None = None) -> Path:  # fmt: skip
    lines = [
        "FileType=text/acmi/tacview",
        "FileVersion=2.2",
        "0,ReferenceTime=2026-01-01T00:00:00Z",
        f"0,ReferenceLongitude={LON0}",
        f"0,ReferenceLatitude={LAT0}",
        f"0,Title={title}",
    ]
    static = {"101": ",Name=Glider,CallSign=A,Color=Blue",
              "102": ",Name=Glider,CallSign=B,Color=Red"}  # fmt: skip
    for k, tk in enumerate(t):
        lines.append(f"#{tk:.3f}")
        for key, r in rows.items():
            if key == "102" and stop is not None and tk > stop:
                if t[k - 1] <= stop:
                    lines.append("-102")
                continue
            n, e, h, roll, pitch, hdg = r[k]
            lat = math.degrees(n / EARTH_RADIUS_M)  # from the reference point
            lon = math.degrees(e / (EARTH_RADIUS_M * math.cos(math.radians(LAT0))))
            extra = static[key] if k == 0 else ""
            lines.append(
                f"{key},T={lon:.9f}|{lat:.9f}|{h:.2f}|{roll:.2f}|{pitch:.2f}|{hdg:.2f}{extra}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


SCENE = """input = "{acmi}"

[output]
size = "1920x1080"
fps = 30

[models.placeholder]
scale = 3.0

[[aircraft]]
object = "101"
name = "A"
color = "#0072B2"

[[aircraft]]
object = "102"
name = "B"
color = "#D55E00"

[[shot]]
from = 0.0
camera = "fit"
bearing = 200
elevation = 25

[overlay.title]
text = "{title}"

[overlay.inset]
show = true

[cone]
look = "rim"
"""


def write(out: Path, kind: str, seed: int, var: Variant = Variant()) -> Path:
    """Write ``kind`` with ``seed`` as variant ``var``: OUT/kind-seed-variant.acmi
    and a scene file next to it; returns the scene file."""
    t, rows, stop = simulate(kind, seed)
    tt, rr = _apply(t, rows, var, seed)
    name = f"{kind}-{seed}-{var.name}"
    acmi = write_acmi(out / f"{name}.acmi", tt, rr, f"Synthetic {kind} ({name})", stop)
    scene = out / f"{name}.toml"
    scene.write_text(SCENE.format(acmi=acmi.name, title=f"Synthetic {kind}"))
    return scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="folder to write into")
    parser.add_argument("--kind", default=",".join(KINDS), help="kinds, comma separated")
    parser.add_argument("--seeds", type=int, default=1, help="seeds per kind (0, 1, ...)")
    parser.add_argument("--variants", action="store_true", help="also write the variants")
    args = parser.parse_args()
    kinds = [k.strip() for k in args.kind.split(",") if k.strip()]
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        parser.error(f"unknown kind {', '.join(bad)}; kinds: {', '.join(KINDS)}")
    variants = VARIANTS if args.variants else VARIANTS[:1]
    n = 0
    for kind in kinds:
        for seed in range(args.seeds):
            for var in variants:
                write(args.out, kind, seed, var)
                n += 1
    print(f"wrote {n} games to {args.out}")


if __name__ == "__main__":
    main()

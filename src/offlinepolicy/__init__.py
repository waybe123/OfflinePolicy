import argparse
import json
import threading
import time
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import gymnasium as gym
import numpy as np
import psutil
import torch as t
from PIL import Image
from torch import nn

t.set_num_threads(3)


def save(img, name="view.png"):
    Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8")).save(name)


def timing(fn):
    with t.no_grad():
        fn()
        if t.cuda.is_available():
            t.cuda.synchronize()
        start = time.perf_counter()
        for i in range(10):
            fn()
        if t.cuda.is_available():
            t.cuda.synchronize()
        return round((time.perf_counter() - start) * 100, 4)


def devices():
    return ["cpu"] + (["cuda"] if t.cuda.is_available() else [])


history = []


def record(value):
    history.append(float(value))


def run(**params) -> dict:
    history.clear()
    t.manual_seed(44)
    np.random.seed(44)
    if t.cuda.is_available():
        t.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    data = experiment(**params)
    mem = psutil.Process().memory_info()
    data.update(
        seconds=round(time.perf_counter() - start, 3),
        peak_RAM_MiB=round(getattr(mem, "peak_wset", mem.rss) / 2**20, 2),
        GPU=t.cuda.get_device_name() if t.cuda.is_available() else "CPU",
        peak_allocated_MiB=round(t.cuda.max_memory_allocated() / 2**20, 2),
        curve=history.copy(),
    )
    Path("report.json").write_text(json.dumps(data, indent=2, default=float))
    return data


busy = threading.Lock()
error = ""


def launch(port: int = 8765):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                self.reply(
                    Path(__file__).with_name("index.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif p == "/state":
                self.reply(
                    json.dumps(
                        dict(
                            busy=busy.locked(),
                            error=error,
                            curve=history,
                            config=defaults,
                        )
                    ).encode()
                )
            elif p[1:] in ["report.json", "view.png"] and Path(p[1:]).is_file():
                self.reply(
                    Path(p[1:]).read_bytes(),
                    "image/png" if p.endswith("png") else "application/json",
                )
            else:
                self.send_error(404)

        def do_POST(self):
            if (
                self.headers.get("Origin") != f"http://127.0.0.1:{port}"
                or self.path != "/run"
                or not busy.acquire(False)
            ):
                return self.send_error(403)

            def job(raw):
                global error
                try:
                    error = ""
                    params = json.loads(raw)
                    assert set(params) == set(defaults)
                    run(**params)
                except Exception as e:
                    error = str(e)
                finally:
                    busy.release()

            threading.Thread(
                target=job,
                args=(self.rfile.read(min(2048, int(self.headers["Content-Length"]))),),
                daemon=True,
            ).start()
            self.reply(b"{}")

    print(f"http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["gui", "benchmark", *actions])
    parser.add_argument("--config", default="{}", help="JSON keyword arguments")
    a = parser.parse_args()
    print(dict(gui=launch, benchmark=run, **actions)[a.command](**json.loads(a.config)))


def inspect():
    return json.loads(Path("report.json").read_text())


defaults = dict(steps=280, samples=2400, alpha=1.0)


def collect(samples=2400, quality=0.5):
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(7)
    buf = []
    ep = 0
    x, _ = env.reset(seed=ep)
    for i in range(samples):
        a = (
            int(x[2] + 0.2 * x[3] > 0)
            if rng.random() < quality
            else int(rng.integers(2))
        )
        y, r, end, tr, _ = env.step(a)
        buf.append([*x, a, r, *y, end, tr, ep])
        x = y
        if end or tr:
            ep += 1
            x, _ = env.reset(seed=ep)
    env.close()
    data = t.Tensor(buf)
    np.savez(f"buffer-{quality}.npz", data=data.numpy(), quality=quality)
    return data


def train(data, algo, steps, alpha, expectile=0.7, beta=3):
    assert (
        algo in ["BC", "DQN", "CQL", "IQL"]
        and data.shape[1] == 13
        and t.isfinite(data).all()
    )

    def net(n):
        return nn.Sequential(
            nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n)
        )

    t.manual_seed(1)
    q, actor, v = net(2), net(2), net(1)
    target = deepcopy(q)
    models = nn.ModuleList([q, actor, v])
    opt = t.optim.Adam(models.parameters(), lr=0.002)
    for i in range(steps):
        batch = data[t.randint(len(data), (128,))]
        x, a, y = batch[:, :4], batch[:, 4].long(), batch[:, 6:10]
        scores = q(x)
        chosen = scores.gather(1, a[:, None]).flatten()
        ce = nn.functional.cross_entropy(actor(x), a, reduction="none")
        with t.no_grad():
            future = v(y).flatten() if algo == "IQL" else target(y).amax(1)
            backup = batch[:, 5] + 0.99 * (1 - batch[:, 10]) * future
        loss = (chosen - backup).square().mean()
        if algo == "BC":
            loss = ce.mean()
        if algo == "CQL":
            loss = loss + alpha * (scores.logsumexp(1) - chosen).mean()
        if algo == "IQL":
            diff = target(x).gather(1, a[:, None]).flatten().detach() - v(x).flatten()
            loss = (
                loss
                + (
                    t.where(diff > 0, expectile, 1 - expectile) * diff.square()
                    + ce * (beta * diff.detach()).exp().clamp(max=100)
                ).mean()
            )
        opt.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(models.parameters(), 5)
        opt.step()
        record(loss.item())
        if i % 20 == 0:
            target.load_state_dict(q.state_dict())
    return actor if algo in ["IQL", "BC"] else q


@t.no_grad()
def evaluate(policy):
    env = gym.make("CartPole-v1")
    scores = []
    for seed in range(500, 510):
        x, _ = env.reset(seed=seed)
        trace = []
        while True:
            a = int(policy(t.Tensor(x)).argmax())
            trace.append([*x, a])
            x, _, end, tr, _ = env.step(a)
            if end or tr:
                break
        scores.append(len(trace))
    env.close()
    np.save("rollout.npy", trace)
    return np.array(scores)


def replay():
    return np.load("rollout.npy")


def experiment(steps=280, samples=2400, alpha=1.0):
    assert 100 <= samples <= 20000 and 1 <= steps <= 2000
    sets = {p: collect(samples, p) for p in [0.0, 0.5, 1.0]}
    rows = []
    for algo, p, n, w in [
        ("BC", 0.5, samples, 0),
        ("DQN", 0.5, samples, 0),
        ("CQL", 0.0, samples, alpha),
        ("CQL", 1.0, samples, alpha),
        ("CQL", 0.5, samples // 2, alpha),
        ("CQL", 0.5, samples, 0.1),
        ("CQL", 0.5, samples, alpha),
        ("IQL", 0.5, samples, 0),
    ]:
        history.clear()
        data = sets[p][:n]
        start = time.perf_counter()
        policy = train(data, algo, steps, w)
        elapsed = time.perf_counter() - start
        scores = evaluate(policy)
        np.save(f"episode{len(rows)}.npy", replay())
        rows.append(
            dict(
                method=algo,
                quality=p,
                N=n,
                alpha=w,
                mean=scores.mean(),
                median=np.median(scores),
                variance=scores.var(),
                success=(scores >= 475).mean(),
                agreement=(policy(data[:, :4]).argmax(1) == data[:, 4])
                .float()
                .mean()
                .item(),
                seconds=elapsed,
            )
        )
    img = np.full((200, 640, 3), 0.1)
    for i, row in enumerate(rows):
        img[199 - int(row["mean"] * 0.39) :, i * 80 + 8 : i * 80 + 70] = (
            [1, 0.37, 0.46] if i > 1 else [0.48, 0.72, 0.95]
        )
    save(img)
    t.save(policy.state_dict(), "iql.pt")
    latency = {}
    for d in devices():
        policy.to(d)
        x = t.zeros(4, device=d)
        latency[d] = timing(lambda: policy(x))
    return dict(
        rows=rows,
        ms=latency,
        action_one={str(k): float(v[:, 4].mean()) for k, v in sets.items()},
    )


def check():
    from unittest.mock import patch

    with patch.object(gym, "make", side_effect=AssertionError):
        for a in ["BC", "DQN", "CQL", "IQL"]:
            assert train(t.zeros(8, 13), a, 2, 1)(t.zeros(4)).isfinite().all()


actions = dict(
    collect=collect,
    train=run,
    inspect=inspect,
    evaluate=inspect,
    replay=replay,
    compare=inspect,
)

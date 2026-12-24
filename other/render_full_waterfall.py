# -*- coding: utf-8 -*-
"""
render_full_waterfall.py -- полная сонограмма заезда без HyScan.

Рисует "водопад" (пинг x дальность) по ВСЕМ пингам канала -- от первого
(когда включили прибор) до последнего. Читает сырые .d/.i напрямую через
sonar_io/reader.py, HyScan не нужен.

Примеры запуска из корня проекта (Windows, PowerShell):
  python other/render_full_waterfall.py                        # оба борта, весь заезд
  python other/render_full_waterfall.py --channel ss-port      # один канал
  python other/render_full_waterfall.py --p0 5000 --p1 8000    # кусок по номерам пингов
  python other/render_full_waterfall.py --nparts 6             # весь заезд на 6 частей (детальнее)
  python other/render_full_waterfall.py --pool 24              # детальнее по дальности (тяжелее)
  python other/render_full_waterfall.py --normalize global     # "как есть", с полосами TVG

Выход: dataset/diagnostics/waterfall_full_<канал>_p<от>-<до>_pool<n>.png
(при --save-npy рядом кладётся .npy с нормализованной матрицей -- удобно
для последующих экспериментов: сетка квадратов, мини-карты и т.п.)

Оси: Y -- номер пинга (0 сверху, ход катера вниз), X -- дальность от антенны
в метрах (1 сэмпл = c/(2*fs) ~ 3.36 мм наклонной дальности).
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")  # только файл на диск, окно не открываем
import matplotlib.pyplot as plt

from sonar_io.reader import open_channel, C_WATER, FS_SS

SAMPLE_M = C_WATER / (2.0 * FS_SS)   # ~0.00336 м на сэмпл (наклонная дальность)


# ------------------------------------------------------------------
# 1. Один пинг -> строка пикселей (усреднение или максимум по pool сэмплов)
# ------------------------------------------------------------------
def pool_ping(amp, pool, mode="mean"):
    """Сжимает пинг по дальности в pool раз.

    mode="mean" -- среднее по блоку (глаже, тише шум);
    mode="max"  -- максимум по блоку (чётче: тонкие яркие линии,
                   края объектов и "хвосты" не размываются).
    Последний блок неполный: валиден, если заполнен более чем наполовину."""
    n = len(amp)
    if n == 0:
        return np.zeros(0, np.float32), np.zeros(0, bool)
    n_col = int(math.ceil(n / pool))
    pad = n_col * pool - n
    if pad:
        amp = np.concatenate([amp, np.zeros(pad, np.float32)])
    blocks = amp.reshape(n_col, pool)
    mean = (blocks.mean(axis=1) if mode == "mean" else blocks.max(axis=1))
    valid = np.ones(n_col, bool)
    if pad:
        valid[-1] = (pool - pad) > pool // 2
    return mean.astype(np.float32), valid


# ------------------------------------------------------------------
# 2. Вся матрица заезда
# ------------------------------------------------------------------
def build_matrix(ch, p0, p1, pool, label, pool_mode="mean"):
    """(n_ping, n_col) log-амплитуд + маска валидных пикселей."""
    n_ping = p1 - p0
    # быстрый проход по длинам пингов (без чтения .d) -> число колонок
    print(f"[{label}] смотрю длины пингов...", flush=True)
    max_len = 0
    t0 = time.time()
    for p in range(p0, p1):
        L = ch.ping_len(p)
        if L > max_len:
            max_len = L
    n_col = int(math.ceil(max_len / pool))
    print(f"[{label}] пингов {n_ping}, макс. {max_len} сэмплов, "
          f"матрица {n_ping} x {n_col} (пиксель ~ {pool * SAMPLE_M:.2f} м)", flush=True)

    mat = np.zeros((n_ping, n_col), np.float32)
    val = np.zeros((n_ping, n_col), bool)
    t0 = time.time()
    for k, p in enumerate(range(p0, p1)):
        px, v = pool_ping(ch.ping_amp(p), pool, pool_mode)
        mat[k, :len(px)] = px
        val[k, :len(px)] = v
        if (k + 1) % 500 == 0 or k + 1 == n_ping:
            done = k + 1
            eta = (time.time() - t0) / done * (n_ping - done)
            print(f"[{label}]   пинг {done}/{n_ping}, "
                  f"прошло {time.time() - t0:.0f} с, осталось ~{eta:.0f} с", flush=True)
    return mat, val


# ------------------------------------------------------------------
# 3. Нормализация под экран
# ------------------------------------------------------------------
def normalize(mat, val, mode, clip_pct=(2.0, 99.7), gamma=1.0):
    """-> (матрица в [0,1], lo, hi). Невалидные пиксели = 0 (чёрные)."""
    out = np.log1p(mat.astype(np.float64))
    if mode == "ping":
        # медиана/MAD по каждому пингу: убирает скачки усиления (TVG)
        # между пингами -- та же логика, что в generate_dataset.py
        for k in range(out.shape[0]):
            v = val[k]
            if v.sum() < 10:
                continue
            row = out[k, v]
            med = np.median(row)
            mad = np.median(np.abs(row - med))
            out[k] = (out[k] - med) / (1.4826 * mad + 1e-6)
    # клиппинг по глобальным перцентилям валидных пикселей
    vv = out[val]
    if vv.size > 5_000_000:          # для скорости берём подвыборку
        vv = vv[::7]
    lo, hi = np.percentile(vv, clip_pct)
    out = np.clip(out, lo, hi)
    out[~val] = lo
    out = (out - lo) / (hi - lo + 1e-9)
    if gamma != 1.0:
        # гамма-контраст: <1 осветляет и вытягивает детали в тенях,
        # >1 затемняет фон и делает яркие объекты контрастнее
        out = out ** gamma
    return out.astype(np.float32), float(lo), float(hi)


# ------------------------------------------------------------------
# 4. Отрисовка
# ------------------------------------------------------------------
def render(mat01, p0, p1, ch_name, pool, args, out_path):
    n_ping, n_col = mat01.shape
    w_in = 12.0
    # высота: стараемся дать >= 1 пиксель экрана на пинг, но не выше max-h
    h_in = min(args.max_h, max(6.0, n_ping / args.dpi))
    fig, ax = plt.subplots(figsize=(w_in, h_in), constrained_layout=True)
    x_max_m = n_col * pool * SAMPLE_M
    im = ax.imshow(mat01, cmap=args.cmap, aspect="auto",
                   interpolation="antialiased",   # без муара и смаза при сжатии
                   extent=(0.0, x_max_m, p1, p0), origin="upper")
    ax.set_xlabel("Дальность от антенны, м")
    ax.set_ylabel("Номер пинга")
    ax.set_title(f"{ch_name}: пинги {p0}–{p1 - 1} (всего {n_ping}), "
                 f"pool={pool} сэмплов/пиксель (~{pool * SAMPLE_M:.2f} м)")
    fig.colorbar(im, ax=ax, shrink=0.5, label="Яркость эха (норм.)")
    fig.savefig(out_path, dpi=args.dpi)
    plt.close(fig)


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Полный водопад заезда без HyScan")
    ap.add_argument("--folder", default=os.path.join(ROOT, "dataset", "001"),
                    help="папка заезда (по умолчанию dataset/001 в корне проекта)")
    ap.add_argument("--channel", default="all",
                    help="ss-port | ss-starboard | all (или имя любого канала)")
    ap.add_argument("--pool", type=int, default=48,
                    help="сэмплов в одном пикселе по дальности (48 ~ 0.16 м/пиксель)")
    ap.add_argument("--pool-mode", choices=["mean", "max"], default="max",
                    help="max = чётче (без смаза тонких линий), mean = глаже")
    ap.add_argument("--p0", type=int, default=0, help="первый пинг")
    ap.add_argument("--p1", type=int, default=None, help="пинг ДО (не включительно)")
    ap.add_argument("--nparts", type=int, default=1,
                    help="разбить диапазон на N частей по пингам")
    ap.add_argument("--part", type=int, default=None,
                    help="нарисовать только часть номер k (1..nparts)")
    ap.add_argument("--normalize", choices=["ping", "global"], default="ping",
                    help="ping = выравнивание по пингу (без TVG-полос), global = как есть")
    ap.add_argument("--cmap", default="copper", help="палитра matplotlib")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--max-h", type=float, default=40.0,
                    help="максимальная высота картинки, дюймы")
    ap.add_argument("--clip", default="2,99.7",
                    help="перцентили клиппинга контраста, например 1,99.5")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="гамма-контраст: <1 светлее/детали в тенях, >1 контрастнее")
    ap.add_argument("--out", default=os.path.join(ROOT, "dataset", "diagnostics"),
                    help="куда сохранять (по умолчанию dataset/diagnostics)")
    ap.add_argument("--save-npy", action="store_true",
                    help="дополнительно сохранить нормализованную матрицу .npy")
    args = ap.parse_args()
    clip_pct = tuple(float(x) for x in args.clip.split(","))

    channels = ["ss-port", "ss-starboard"] if args.channel == "all" else [args.channel]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for ch_name in channels:
        ch = open_channel(args.folder, ch_name)
        p1 = ch.n_pings if args.p1 is None else min(args.p1, ch.n_pings)
        if p1 - args.p0 < 2:
            raise SystemExit(f"диапазон пингов {args.p0}..{p1} пуст (в канале {ch.n_pings})")

        # разбиение на равные части по пингам
        if args.nparts > 1:
            edges = np.linspace(args.p0, p1, args.nparts + 1).astype(int)
            ranges = [(int(edges[i]), int(edges[i + 1])) for i in range(args.nparts)]
        else:
            ranges = [(args.p0, p1)]
        if args.part is not None:
            if not 1 <= args.part <= len(ranges):
                raise SystemExit(f"--part {args.part}, а частей {len(ranges)}")
            ranges = [ranges[args.part - 1]]

        for (a, b) in ranges:
            tag = f"{ch_name}_p{a}-{b}"
            t0 = time.time()
            print(f"=== {tag} ===", flush=True)
            mat, val = build_matrix(ch, a, b, args.pool, tag, args.pool_mode)
            mat01, lo, hi = normalize(mat, val, args.normalize, clip_pct, args.gamma)
            clip = f"клиппинг по перцентилям [{lo:.3f}, {hi:.3f}]"
            if args.normalize == "ping":
                print(f"[{tag}] нормализация: медиана/MAD по пингу; {clip}", flush=True)
            else:
                print(f"[{tag}] нормализация: как есть (log1p); {clip}", flush=True)
            stem = f"waterfall_full_{tag}_pool{args.pool}_{args.pool_mode}"
            out_png = out_dir / (stem + ".png")
            render(mat01, a, b, ch_name, args.pool, args, out_png)
            print(f"[{tag}] PNG: {out_png} "
                  f"({out_png.stat().st_size / 1e6:.1f} МБ, всего {time.time() - t0:.0f} с)",
                  flush=True)
            if args.save_npy:
                out_npy = out_dir / (stem + ".npy")
                np.save(out_npy, mat01.astype(np.float16))
                print(f"[{tag}] NPY: {out_npy}", flush=True)


if __name__ == "__main__":
    main()

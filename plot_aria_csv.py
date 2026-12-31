#!/usr/bin/env python3
"""Plot the CSV files written by export_aria_gen2_sensors.py, one PNG per CSV.

Usage:
  python plot_aria_csv.py /path/to/csv_folder [--out /path/to/plots]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'font.size': 11, 'text.color': INK, 'axes.labelcolor': MUTED,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': GRID,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.titlesize': 11, 'axes.titlelocation': 'left', 'legend.frameon': False,
})


def figure(title, rows=1):
    fig, axes = plt.subplots(rows, 1, figsize=(10, 1.4 + 2.6 * rows),
                             squeeze=False, layout='constrained')
    fig.suptitle(title, x=0.01, ha='left', fontsize=14, fontweight='bold')
    return fig, list(axes[:, 0])


def per_second(t, y):
    """Minimum, median and maximum of y in each one-second bin."""
    g = pd.Series(np.asarray(y)).groupby(np.floor(np.asarray(t)).astype(int))
    return g.median().index / 60, g.min(), g.median(), g.max()


def envelope(ax, t, y, color=BLUE):
    x, low, mid, high = per_second(t, y)
    ax.fill_between(x, low, high, color=color, alpha=0.22, linewidth=0, label='1 s range')
    ax.plot(x, mid, color=color, linewidth=1.4, label='1 s median')


def vectors(df, column, flag):
    """Parse a JSON vector column, keeping only rows marked valid."""
    d = df[df[flag]]
    return d.relative_time_s.to_numpy(), np.array([json.loads(v) for v in d[column]])


def imu(df, side):
    fig, (a, g) = figure(f'{side} IMU: acceleration and rotation', 2)
    t, v = vectors(df, 'accel_msec2', 'accel_valid')
    envelope(a, t, np.linalg.norm(v, axis=1))
    a.set_title('Acceleration magnitude, including gravity (m/s²)')
    a.legend(ncol=2, loc='upper right')
    t, v = vectors(df, 'gyro_radsec', 'gyro_valid')
    envelope(g, t, np.linalg.norm(v, axis=1))
    g.set_title('Angular velocity magnitude (rad/s)')
    return fig


def mag(df):
    fig, (ax,) = figure('Magnetometer: magnetic field by axis')
    t, v = vectors(df, 'mag_tesla', 'mag_valid')
    for i, (name, color) in enumerate(zip('xyz', (BLUE, ORANGE, AQUA))):
        x, _, mid, _ = per_second(t, v[:, i] * 1e6)
        ax.plot(x, mid, color=color, linewidth=1.6, label=f'{name} axis')
    ax.set_title('1 s median (µT)')
    fig.legend(ncol=3, loc='outside upper right')
    return fig


def ppg(df):
    fig, (a, b) = figure('PPG: raw sensor value', 2)
    envelope(a, df.relative_time_s, df.value / 1000)
    a.set_title('Whole recording (thousands)')
    a.set_ylim(top=df.value.max() / 1000 * 1.2)
    a.legend(ncol=2, loc='upper center')
    start = df.relative_time_s.iloc[-1] / 2
    part = df[df.relative_time_s.between(start, start + 10)]
    b.plot(part.relative_time_s - start, part.value / 1000, color=BLUE, linewidth=1.6)
    b.set_title(f'Ten seconds starting {start / 60:.1f} min into the recording (thousands)')
    return fig


def eyegaze(df):
    fig, axes = figure('Processed eye gaze (gaps are invalid samples)', 2)
    t = df.relative_time_s / 60
    for ax, name in zip(axes, ('yaw', 'pitch')):
        ax.plot(t, df[name].where(df.combined_gaze_valid), color=BLUE, linewidth=0.8)
        ax.set_title(f'Combined gaze {name} (rad)')
    return fig


def temperature(df):
    fig, (ax,) = figure('Temperature at three places on the glasses')
    groups = [('Front frame', 'TEMP_FRONT_', BLUE),
              ('Nose pad', 'TEMP_NOSE_PAD', ORANGE),
              ('Left temple', 'TEMP_LEFT_TEMPLE_', AQUA)]
    for label, prefix, color in groups:
        part = df[df.sensor_name.str.startswith(prefix)]
        mean = part.groupby(part.relative_time_s.astype(int)).temperature_celsius.mean()
        ax.plot(mean.index / 60, mean, color=color, linewidth=1.8, label=label)
    ax.set_title('Mean of the physical sensors in each place (°C)')
    ax.legend(ncol=3, loc='lower right')
    return fig


def barometer(df):
    fig, (ax,) = figure('Barometer: air pressure')
    envelope(ax, df.relative_time_s, df.pressure / 100)
    ax.set_title('Pressure (hPa)')
    ax.ticklabel_format(axis='y', useOffset=False)
    ax.legend(ncol=2, loc='upper right')
    return fig


def als(df):
    fig, (ax,) = figure('Ambient light sensor')
    ax.plot(df.relative_time_s / 60, df.lux, color=BLUE, linewidth=1.2)
    ax.set_title('Illuminance (lux)')
    return fig


PLOTS = {
    'imu_left': lambda d: imu(d, 'Left'),
    'imu_right': lambda d: imu(d, 'Right'),
    'ppg': ppg, 'eyegaze': eyegaze, 'temperature': temperature,
    'baro0': barometer, 'mag0': mag, 'als': als,
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, help='Folder holding the exported CSV files')
    p.add_argument('--out', type=Path, help='Output folder (default: <folder>/plots)')
    args = p.parse_args()
    out = args.out or args.folder / 'plots'
    out.mkdir(parents=True, exist_ok=True)
    for name, plot in PLOTS.items():
        path = args.folder / f'{name}.csv'
        if not path.is_file():
            print(f'{name}: no CSV, skipped')
            continue
        fig = plot(pd.read_csv(path, low_memory=False))
        for ax in fig.axes:
            ax.set_xlabel('Time since recording start (min)')
        if name == 'ppg':
            fig.axes[1].set_xlabel('Seconds')
        fig.savefig(out / f'{name}.png', dpi=200)
        plt.close(fig)
        print(f'{name}: {out / (name + ".png")}')


if __name__ == '__main__':
    main()

"""Generate a spatial temperature map from an AHT20 CSV.

Install dependencies:
    python3 -m pip install pandas numpy matplotlib

Place this script and aht20_sample_simulated_coordinates.csv in one folder.
Run from that folder:
    python3 aht20_spatial_map.py

Or supply a CSV path and output filename:
    python3 aht20_spatial_map.py readings.csv --output my_map.png

Required columns:
    x_m, y_m: sensor positions in metres
    field1: temperature in degrees Celsius

The script plots every input row. Repeated positions are averaged. Linear
interpolation on a triangular mesh produces a continuous temperature surface
inside the boundary enclosing the sample points. The smooth colors between
samples are estimates. Areas outside that boundary appear gray. Black dots
mark the input positions. Interpolation can span unsampled gaps and does not
account for walls. With fewer than three non-collinear points, the script
displays the sample points alone.

The supplied sample uses synthetic coordinates assigned to readings collected
at different times. Its spatial pattern is a demonstration. For a physical
survey, use measured positions and readings from a suitable time window.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


DEFAULT_CSV = 'aht20_sample_simulated_coordinates.csv'


def load_samples(source):
    """Read finite numeric coordinates and temperatures without inventing values."""
    data = pd.read_csv(source)
    required = ['x_m', 'y_m', 'field1']
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f'CSV is missing required columns: {sorted(missing)}')
    if data.empty:
        raise ValueError('CSV contains no measurements.')
    for column in required:
        data[column] = pd.to_numeric(data[column], errors='raise')
    if not np.isfinite(data[required].to_numpy()).all():
        raise ValueError('Coordinates and temperatures must contain finite numbers in every row.')
    return data


def interpolate_temperature(samples, resolution=300):
    """Interpolate within the sample hull, preserving masks outside it."""
    triangulation = mtri.Triangulation(samples['x_m'], samples['y_m'])
    interpolator = mtri.LinearTriInterpolator(triangulation, samples['field1'])
    x = np.linspace(samples['x_m'].min(), samples['x_m'].max(), resolution)
    y = np.linspace(samples['y_m'].min(), samples['y_m'].max(), resolution)
    grid_x, grid_y = np.meshgrid(x, y)
    temperature = interpolator(grid_x, grid_y)
    return grid_x, grid_y, temperature


def plot_map(data, output_path):
    # Sorting by coordinates puts each reading in its spatial position,
    # regardless of the back-and-forth order in which the CSV was recorded.
    samples = data.groupby(['x_m', 'y_m'], as_index=False)['field1'].mean()
    coordinates = samples[['x_m', 'y_m']].to_numpy()
    spans_area = np.linalg.matrix_rank(coordinates - coordinates.mean(axis=0)) == 2

    # Keep a visible color range when every sample has the same temperature.
    low = samples['field1'].min()
    high = samples['field1'].max()
    if low == high:
        low, high = low - 0.5, high + 0.5
    normalization = Normalize(vmin=low, vmax=high)
    color_map = plt.colormaps['turbo'].copy()
    color_map.set_bad('#e6e9ed')

    fig, ax = plt.subplots(figsize=(9, 8))
    fig.subplots_adjust(left=0.11, right=0.86, top=0.85, bottom=0.20)
    fig.suptitle('AHT20 temperature gradient map', fontsize=19, fontweight='bold', y=0.97)
    simulated = (
        'coordinate_source' in data.columns
        and data['coordinate_source'].astype(str).str.contains('simulated', case=False).any()
    )
    subtitle = 'Interpolated demonstration with simulated coordinates' if simulated else 'Interpolated temperature surface'
    fig.text(0.5, 0.917, subtitle, ha='center', fontsize=11)

    if spans_area:
        grid_x, grid_y, temperatures = interpolate_temperature(samples)
        ax.set_facecolor('#e6e9ed')
        artist = ax.contourf(
            grid_x, grid_y, temperatures, levels=np.linspace(low, high, 150),
            cmap=color_map, norm=normalization,
        )
        ax.scatter(samples['x_m'], samples['y_m'], s=9, c='#202020', alpha=0.45,
                   linewidths=0, zorder=3, clip_on=False)
        detail = 'Dots mark sample positions. Colors between them are interpolated estimates.'
    else:
        artist = ax.scatter(
            samples['x_m'], samples['y_m'], c=samples['field1'],
            cmap=color_map, norm=normalization, s=90, edgecolors='#333333', linewidths=0.5,
        )
        ax.margins(0.1)
        detail = 'More non-collinear sample positions are needed for a 2D temperature surface.'

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x position (m)', fontsize=12)
    ax.set_ylabel('y position (m)', fontsize=12)
    label = 'Mean temperature at position (°C)' if len(samples) < len(data) else 'Temperature (°C)'
    fig.colorbar(artist, ax=ax, label=label, fraction=0.045, pad=0.035)
    fig.text(0.11, 0.095, detail, fontsize=10)
    fig.text(0.11, 0.060, f'{len(data)} readings at {len(samples)} unique positions. All input rows included.', fontsize=10)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor='white')
    plt.close(fig)
    print(f'Saved {output_path.resolve()}')
    print(f'Temperature range: {samples.field1.min():.2f} to {samples.field1.max():.2f} °C')
    if simulated:
        print('The input contains simulated coordinates. This map is a demonstration.')


def main():
    parser = argparse.ArgumentParser(description='Plot AHT20 temperature at x/y coordinates.')
    parser.add_argument('source', nargs='?', default=DEFAULT_CSV, help='Input CSV path')
    parser.add_argument('--output', default='AHT20_Spatial_Map.png', help='Output image path')
    args = parser.parse_args()
    data = load_samples(args.source)
    plot_map(data, Path(args.output))


if __name__ == '__main__':
    main()

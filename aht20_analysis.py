"""Plot AHT20 readings from a ThingSpeak CSV.

Install dependencies with:
    python3 -m pip install pandas numpy matplotlib tzdata

Run with the public sample:
    python3 aht20_analysis.py

Run with a downloaded CSV:
    python3 aht20_analysis.py feed.csv --output my_temperature_plot.png

The CSV needs created_at (timestamps, UTC if no offset) and field1 (temperature
in degrees Celsius). The plot shows hourly temperature means and the latest
day's readings and change rates in degrees Celsius per minute.
"""

import argparse
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

# These settings can be changed for your measurements.
SAMPLE_URL = 'https://thingspeak.mathworks.com/channels/3341086/feed.csv'
TIMEZONE = ZoneInfo('America/Toronto')
MAX_GAP_MINUTES = 10

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('source', nargs='?', default=SAMPLE_URL, help='CSV path or URL (default: public sample)')
parser.add_argument('--output', default='AHT20_Temperature_Analysis.png', help='Output PNG path')
args = parser.parse_args()

# Read, validate and sort the two columns used in this analysis.
data = pd.read_csv(args.source)
missing = {'created_at', 'field1'} - set(data.columns)
if missing:
    raise ValueError(f'CSV is missing required columns: {sorted(missing)}')
if data.empty:
    raise ValueError('CSV contains no readings.')
data['time'] = pd.to_datetime(data['created_at'].astype(str).str.replace(' UTC', '', regex=False),
                            format='mixed', utc=True, errors='raise')
data['time'] = data['time'].dt.tz_convert(TIMEZONE)
data['temperature'] = pd.to_numeric(data['field1'], errors='raise')
data = data.sort_values('time').reset_index(drop=True)
if data['time'].isna().any() or not np.isfinite(data['temperature']).all():
    raise ValueError('Every row must have a timestamp and a finite numeric temperature.')
if not data['time'].is_unique:
    raise ValueError('Duplicate timestamps found. Resolve duplicate readings before calculating rates.')

# Divide the temperature difference by the actual elapsed minutes.
# Leave rates unavailable when the interval exceeds MAX_GAP_MINUTES.
data['minutes'] = data['time'].diff().dt.total_seconds() / 60
data['rate'] = (data['temperature'].diff() / data['minutes']).where(
    data['minutes'].gt(0) & data['minutes'].le(MAX_GAP_MINUTES)
)
data['segment'] = data['minutes'].gt(MAX_GAP_MINUTES).cumsum()

# Build the date-by-hour grid. Missing hours stay NaN and appear gray.
data['date'] = data['time'].dt.normalize()
data['hour'] = data['time'].dt.hour
dates = pd.date_range(data['date'].min(), data['date'].max(), freq='D')
hours = list(range(data['hour'].min(), data['hour'].max() + 1))
means = data.pivot_table(index='date', columns='hour', values='temperature', aggfunc='mean')
means = means.reindex(index=dates, columns=hours)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.labelcolor': '#263544', 'text.color': '#263544',
                     'xtick.color': '#455463', 'ytick.color': '#455463'})
fig = plt.figure(figsize=(12, 10.8), facecolor='white')
grid = fig.add_gridspec(3, 2, width_ratios=[1, 0.025], height_ratios=[1.2, 1, 0.9],
                       left=0.105, right=0.91, top=0.87, bottom=0.12,
                       hspace=0.65, wspace=0.035)
ax_heat = fig.add_subplot(grid[0, 0])
ax_color = fig.add_subplot(grid[0, 1])
ax_temp = fig.add_subplot(grid[1, 0])
ax_rate = fig.add_subplot(grid[2, 0], sharex=ax_temp)
fig.text(0.105, 0.962, 'AHT20 temperature over time', fontsize=23, fontweight='bold')
date_range = f'{data.time.min():%Y-%m-%d} to {data.time.max():%Y-%m-%d}'
fig.text(0.105, 0.926, f'{len(data)} samples, {date_range} · Time zone {TIMEZONE.key}', fontsize=11)

cmap = plt.colormaps['YlOrRd'].copy()
cmap.set_bad('#eceff2')
heat = ax_heat.imshow(np.ma.masked_invalid(means.to_numpy()), cmap=cmap,
                      vmin=data.temperature.min(), vmax=data.temperature.max(), aspect='auto')
ax_heat.set_title('Hourly heat map', loc='left', pad=13, fontsize=14, fontweight='bold')
ax_heat.set_xticks(range(len(hours)), [f'{hour:02d}:00' for hour in hours])
ax_heat.set_yticks(range(len(dates)), [day.strftime('%b %d') for day in dates])
ax_heat.set_xlabel(f'Hour beginning ({TIMEZONE.key})')
ax_heat.set_xticks(np.arange(-0.5, len(hours), 1), minor=True)
ax_heat.set_yticks(np.arange(-0.5, len(dates), 1), minor=True)
ax_heat.grid(which='minor', color='white', linewidth=2)
ax_heat.tick_params(which='minor', bottom=False, left=False)
for row in range(len(dates)):
    for col in range(len(hours)):
        value = means.iloc[row, col]
        if pd.notna(value):
            color = 'white' if heat.norm(value) > 0.65 else '#263544'
            ax_heat.text(col, row, f'{value:.2f}', ha='center', va='center', color=color, fontsize=10)
fig.colorbar(heat, cax=ax_color, label='Sample mean (°C)')
ax_heat.text(0, -0.32, 'Each colored cell averages available readings in that hour. Gray cells have no readings.',
             transform=ax_heat.transAxes, fontsize=10, color='#52616f')

# Show detail for the latest local calendar day in the input.
focus = data[data['date'] == data['date'].max()].copy()
focus.loc[focus.index[0], 'rate'] = np.nan
focus_label = focus.time.iloc[0].strftime('%B %d, %Y')
for _, segment in focus.groupby('segment'):
    ax_temp.plot(segment.time, segment.temperature, color='#236b8e', marker='o', markersize=2.7, linewidth=1.4)
ax_temp.set_title(f'{focus_label} readings', loc='left', pad=13, fontsize=14, fontweight='bold')
ax_temp.set_ylabel('Temperature (°C)')
ax_temp.grid(axis='y', alpha=0.2)
first, last = focus.iloc[0], focus.iloc[-1]
ax_temp.annotate(f'{first.temperature:.2f} °C', (first.time, first.temperature),
                 xytext=(5, 14), textcoords='offset points', fontsize=11)
if len(focus) > 1:
    ax_temp.annotate(f'{last.temperature:.2f} °C', (last.time, last.temperature),
                     xytext=(-5, -18), ha='right', textcoords='offset points', fontsize=11)
ax_temp.set_ylim(focus.temperature.min() - 0.28, focus.temperature.max() + 0.2)
ax_temp.tick_params(labelbottom=False)
for index in focus.index[focus.minutes > MAX_GAP_MINUTES]:
    if index > focus.index.min():
        gap_start = data.loc[index-1, 'time']
        gap_end = data.loc[index, 'time']
        ax_temp.axvspan(gap_start, gap_end, color='#eceff2', zorder=0)
        ax_rate.axvspan(gap_start, gap_end, color='#eceff2', zorder=0)
ax_temp.text(0, -0.14, f'Lines stop across gaps longer than {MAX_GAP_MINUTES:g} minutes. Gray shading marks those gaps.',
             transform=ax_temp.transAxes, fontsize=10, color='#52616f')

for index, row in focus.iterrows():
    if pd.notna(row.rate):
        ax_rate.plot([data.loc[index-1, 'time'], row.time], [row.rate, row.rate],
                     color='#b24f2f' if row.rate > 0 else '#236b8e', linewidth=1.6)
ax_rate.axhline(0, color='#65727e', linewidth=0.8)
ax_rate.set_title('Temperature change between consecutive samples', loc='left', pad=13,
                  fontsize=14, fontweight='bold')
ax_rate.set_ylabel('Change rate (°C/min)')
ax_rate.set_xlabel(f'{focus_label} ({TIMEZONE.key})')
ax_rate.grid(axis='y', alpha=0.2)
ax_rate.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=9, tz=TIMEZONE))
ax_rate.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz=TIMEZONE))
ax_rate.set_xlim(first.time - pd.Timedelta(minutes=5), last.time + pd.Timedelta(minutes=8))
source_label = args.source if args.source == SAMPLE_URL else Path(args.source).name
fig.text(0.105, 0.053, 'Columns used  created_at (time) and field1 (temperature in °C).', fontsize=9)
fig.text(0.105, 0.033, f'Source  {source_label}', fontsize=9, color='#52616f')
output_path = Path(args.output)
output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path, dpi=180, facecolor='white')
plt.close(fig)
print(f'Saved {output_path.resolve()}')
print(f'All {len(data)} readings included in heat map.')
print(f'{focus_label} samples:', len(focus))
print('Valid consecutive-pair rates:', data.rate.count())
print(f'{focus_label} temperature change: {last.temperature - first.temperature:.2f} °C')
print('Hourly means:', means.dropna(how='all').to_string())

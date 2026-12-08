"""Assign every image to a capture group from its filename (source clip, time segment or photo burst)."""
import re
from datetime import datetime
import numpy as np
import pandas as pd

FRAME = re.compile(r'^(\d{5})_(dji_fly_)?(\d{8}_\d{6})(?:_\d+)?_f(\d+)_t([\d.]+)s\.jpg$')


def parse(names):
    rows = []
    for n in names:
        m = FRAME.match(n)
        if m:
            rows.append({'image': n, 'source': 'drone_frame' if m.group(2) else 'video_frame',
                         'clip': ('dji_' if m.group(2) else 'vid_') + m.group(3), 'time_s': float(m.group(5))})
        else:
            t = datetime.strptime(n[:15], '%Y%m%d_%H%M%S')
            rows.append({'image': n, 'source': 'smartphone', 'clip': 'phone_' + n[:8],
                         'time_s': (t - t.replace(hour=0, minute=0, second=0)).total_seconds()})
    return pd.DataFrame(rows).sort_values(['clip', 'time_s']).reset_index(drop=True)


def cut_at_largest_gaps(times: np.ndarray, n_groups: int) -> np.ndarray:
    """Split a time-ordered sequence into n contiguous blocks at its n-1 largest gaps."""
    if n_groups <= 1 or len(times) < 2:
        return np.zeros(len(times), int)
    gaps = np.diff(times)
    cuts = np.sort(np.argsort(gaps)[-(n_groups - 1):])
    labels = np.zeros(len(times), int)
    for k, c in enumerate(cuts, 1):
        labels[c + 1:] = k
    return labels


def assign_groups(df: pd.DataFrame, long_clip_segments: int = 6, phone_blocks: int = 24) -> pd.DataFrame:
    df = df.copy()
    df['group'] = df['clip']
    for clip, sub in df.groupby('clip'):
        n = len(sub)
        if clip.startswith('phone_'):
            k = phone_blocks
        elif clip.startswith('vid_') and n >= 20:
            k = long_clip_segments
        else:
            k = 1
        lab = cut_at_largest_gaps(sub['time_s'].to_numpy(), k)
        df.loc[sub.index, 'group'] = [f'{clip}_g{l:02d}' if k > 1 else clip for l in lab]
    return df

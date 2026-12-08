"""Group-separated train/val/test split for the blueberry release.

Capture groups (stated rules):
  * smartphone photos: a new group starts after a pause of >= PHONE_GAP_S between shots;
  * video frames: a new segment starts after a gap of >= VIDEO_GAP_S between retained frames;
  * each DJI clip is one group.
Whole groups are assigned to splits (70/15/15 of images), balancing per-class berry counts and
per-class image presence, and requiring each of val/test to contain every source and over-ripe
berries from at least two groups. Deterministic (seed 42).
"""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
from capture_groups import parse

PHONE_GAP_S, VIDEO_GAP_S = 15.0, 4.0
C = ['green_immature', 'pale_pink', 'pink_turns_purple', 'fully_ripe', 'over_ripe']
SPLITS = ['train', 'val', 'test']
TARGET = np.array([0.70, 0.15, 0.15])


def groups_by_rule(df):
    df = df.sort_values(['clip', 'time_s']).copy()
    out = []
    for clip, sub in df.groupby('clip'):
        gap = PHONE_GAP_S if clip.startswith('phone_') else VIDEO_GAP_S if clip.startswith('vid_') else np.inf
        k = (sub.time_s.diff().fillna(0) >= gap).cumsum()
        out.append(pd.Series([f'{clip}_g{int(v):02d}' if gap != np.inf else clip for v in k], index=sub.index))
    df['group'] = pd.concat(out)
    return df


def build(counts: pd.DataFrame, seed=42, restarts=400):
    df = groups_by_rule(parse(counts.image.tolist()).merge(counts, on='image'))
    G = df.groupby('group')
    gnames = list(G.groups)
    inst = G[[f'xml_{c}' for c in C]].sum().loc[gnames].to_numpy(float)
    pres = G[[f'xml_{c}' for c in C]].agg(lambda s: (s > 0).sum()).loc[gnames].to_numpy(float)
    nimg = G.size().loc[gnames].to_numpy(float)
    src = G.source.first().loc[gnames].to_numpy()
    over_g = inst[:, 4] > 0
    tot_i, tot_p, tot_n = inst.sum(0), pres.sum(0), nimg.sum()

    def score(a):
        s = 0.0
        for k in range(3):
            m = a == k
            if k > 0:
                if m.sum() == 0 or (over_g & m).sum() < 2 or len(set(src[m])) < 3:
                    s += 1e3
            s += 8 * ((nimg[m].sum() / tot_n - TARGET[k]) / TARGET[k]) ** 2
            s += (((inst[m].sum(0) / tot_i) - TARGET[k]) / TARGET[k]) ** 2 @ np.array([1, 2, 2, 1, 3])
            s += (((pres[m].sum(0) / tot_p) - TARGET[k]) / TARGET[k]) ** 2 @ np.array([1, 2, 2, 1, 3])
        return s

    rng = np.random.default_rng(seed)
    best, best_s = None, np.inf
    for _ in range(restarts):
        a = rng.choice(3, size=len(gnames), p=TARGET)
        s = score(a)
        improved = True
        while improved:  # local search: move one group, or swap two
            improved = False
            for i in rng.permutation(len(gnames)):
                for k in range(3):
                    if k == a[i]:
                        continue
                    b = a.copy(); b[i] = k; sb = score(b)
                    if sb < s - 1e-12:
                        a, s, improved = b, sb, True
            for i in rng.permutation(len(gnames))[:20]:
                for j in rng.permutation(len(gnames))[:20]:
                    if a[i] == a[j]:
                        continue
                    b = a.copy(); b[i], b[j] = b[j], b[i]; sb = score(b)
                    if sb < s - 1e-12:
                        a, s, improved = b, sb, True
        if s < best_s:
            best, best_s = a.copy(), s
    gmap = {g: SPLITS[k] for g, k in zip(gnames, best)}
    df['split'] = df.group.map(gmap)
    return df, best_s


def summary(df):
    rows = []
    for sp in SPLITS:
        d = df[df.split == sp]
        r = {'split': sp, 'images': len(d), 'groups': d.group.nunique(),
             'smartphone': int((d.source == 'smartphone').sum()), 'video_frame': int((d.source == 'video_frame').sum()),
             'drone_frame': int((d.source == 'drone_frame').sum()), 'berries': int(d.xml_total.sum())}
        for c in C:
            r[f'{c}_berries'] = int(d[f'xml_{c}'].sum())
            r[f'{c}_images'] = int((d[f'xml_{c}'] > 0).sum())
        r['over_ripe_groups'] = int(d[d.xml_over_ripe > 0].group.nunique())
        rows.append(r)
    return pd.DataFrame(rows)


def boundary_gaps(df):
    """Smallest time gap between consecutive images of the same clip that fall in different splits."""
    out = {}
    for clip, sub in df.sort_values('time_s').groupby('clip'):
        d = sub.time_s.diff()[sub.split != sub.split.shift()].dropna()
        if len(d):
            out[clip] = float(d.min())
    return out


if __name__ == '__main__':
    counts = pd.read_csv(sys.argv[1])
    df, s = build(counts)
    print('objective', round(s, 4), 'groups', df.group.nunique())
    print(df.groupby(['source']).group.nunique().to_dict())
    sm = summary(df)
    print(sm.T.to_string())
    print('min gap between neighbouring images in different splits (s):', boundary_gaps(df))
    df[['image', 'source', 'clip', 'time_s', 'group', 'split']].to_csv(sys.argv[2], index=False)
    sm.to_csv(sys.argv[2].replace('.csv', '_summary.csv'), index=False)

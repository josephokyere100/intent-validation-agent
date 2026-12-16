"""Reads the ColO-RAN dataset: the reference values of the network model and the 12 network states.

ColO-RAN (Polese et al., IEEE Trans. Mobile Computing, 2023; github.com/wineslab/colosseum-oran-coloran-dataset,
GPL-3.0) was collected with srsRAN on the Colosseum wireless emulator: 7 base stations, 42 users, three slices per
base station (slice 0 eMBB, slice 1 mMTC, slice 2 URLLC), three scheduling policies and several slice
configurations. Each CSV row is a periodic per-user report with downlink and uplink bitrate, buffer size, and PRBs
requested and granted. The dataset is not included in this repository: fetch() clones it.

    inspect(), stats()   the columns and the per-slice statistics
    reference()          the medians used by network_model.build (saved in data/coloran_reference.json)
    build_states()       writes data/network_states.json: 12 measurement windows, from the least to the most loaded

A network state is one 10-second measurement window of one base station in one experiment. Each slice's per-user
rates are the measured ones and its capacity follows the PRBs it was given in that window; users, latency and 5QIs
stay as in the network model.
"""

import glob
import json
import os
import random
import statistics
import subprocess
from collections import defaultdict

REPOSITORY = "https://github.com/wineslab/colosseum-oran-coloran-dataset"
# on Colab the dataset is cloned to the fast local disk, not to Google Drive
DEFAULT_DIR = "/content/coloran" if os.path.isdir("/content") else "coloran"
SLICES = {0: "embb", 1: "mmtc", 2: "urllc"}          # ColO-RAN slice ids
N_STATES = 12
WINDOW_MS = 10_000          # one network state = 10 s of reports
MIN_SHARE = 0.25            # a state needs at least 25% of each slice's median downlink rate (no idle windows)
MAX_GROUPS = 1500           # base-station runs read (a seeded sample, for speed)

# column names are matched by these fragments (lower case); inspect() shows what the files contain
COLUMNS = {
    "time": ["timestamp", "time"],
    "slice": ["slice_id", "slice"],
    "dl_rate": ["tx_brate downlink", "dl_brate", "tx_brate"],
    "ul_rate": ["rx_brate uplink", "ul_brate", "rx_brate"],
    "prb_granted": ["sum_granted_prbs", "granted_prb"],
    "prb_requested": ["sum_requested_prbs", "requested_prb"],
    "prb_slice": ["slice_prb"],
    "ue": ["imsi", "rnti", "ue_id"],
    "dl_buffer": ["dl_buffer"],
    "ul_buffer": ["ul_buffer"],
    "num_ues": ["num_ues"],
    "policy": ["scheduling_policy"],
}


def fetch(folder=DEFAULT_DIR):
    """Clones the dataset repository if needed and returns its CSV files."""
    if not os.path.exists(folder):
        subprocess.run(["git", "clone", "--depth", "1", REPOSITORY, folder], check=True)
    return sorted(glob.glob(f"{folder}/**/*.csv", recursive=True))


def find_column(header, key):
    """Index of the column for `key`, or None."""
    names = [h.strip().lower() for h in header]
    for fragment in COLUMNS[key]:
        for i, name in enumerate(names):
            if fragment in name:
                return i
    return None


def inspect(folder=DEFAULT_DIR, n=3):
    """Prints the columns and first row of the first n CSV files, and how columns are matched."""
    files = fetch(folder)
    print(len(files), "CSV files")
    for path in files[:n]:
        with open(path) as f:
            header = f.readline().strip().split(",")
            first = f.readline().strip().split(",")
        print("\n", path)
        print("  columns:", header)
        print("  first row:", first)
        print("  mapping:", {k: (header[i] if (i := find_column(header, k)) is not None else None) for k in COLUMNS})


def per_user_files(files):
    """{group: [per-user metric files]}, where a group is one base station in one experiment
    (e.g. rome_static_medium/sched0/tr0/exp1/bs1). Base-station summary files are skipped."""
    groups = defaultdict(list)
    for path in files:
        if "/slices_bs" in path and path.endswith("_metrics.csv"):
            groups[os.path.dirname(os.path.dirname(path))].append(path)
    return dict(groups)


def read_group(paths):
    """All per-user rows of one base station: [(time_ms, slice, user, dl, ul, slice_prb, granted, requested)]."""
    rows = []
    for path in paths:
        with open(path) as f:
            header = f.readline().strip().split(",")
            column = {k: find_column(header, k) for k in COLUMNS}
            if column["slice"] is None or column["dl_rate"] is None or column["time"] is None:
                continue
            user = os.path.basename(path).split("_")[0]
            for line in f:
                cells = line.rstrip("\n").split(",")

                def number(key):
                    i = column[key]
                    try:
                        return (float(cells[i]) if i is not None and i < len(cells) and cells[i] not in ("", "nan")
                                else None)
                    except ValueError:
                        return None
                time_ms, slice_id = number("time"), number("slice")
                if time_ms is None or slice_id is None or int(slice_id) not in SLICES:
                    continue
                rows.append((time_ms, SLICES[int(slice_id)], user, number("dl_rate"), number("ul_rate"),
                             number("prb_slice"), number("prb_granted"), number("prb_requested")))
    return rows


_CACHE = {}


def read_windows(files, max_groups=MAX_GROUPS, seed=0, folder=DEFAULT_DIR):
    """[(window key, {slice: {'dl': [...], 'ul': [...], 'granted': [...], 'given': [...], 'ues': set()}})].

    A window is WINDOW_MS of reports from all users of one base station. Only windows where all three slices
    report and the eMBB slice carries traffic are kept. The result is cached, as reading takes a few minutes."""
    key = (len(files), files[0] if files else None, max_groups, seed)
    if key not in _CACHE:
        _CACHE[key] = _read_windows(files, max_groups, seed, folder)
    return _CACHE[key]


def _read_windows(files, max_groups, seed, folder):
    groups = per_user_files(files)
    group_keys = sorted(groups)
    if max_groups and len(group_keys) > max_groups:
        group_keys = sorted(random.Random(seed).sample(group_keys, max_groups))
    windows = []
    for count, group in enumerate(group_keys, 1):
        rows = read_group(groups[group])
        if not rows:
            continue
        start = min(r[0] for r in rows)
        by_window = defaultdict(lambda: defaultdict(lambda: dict(dl=[], ul=[], granted=[], given=[], ues=set())))
        for time_ms, slice_, user, dl, ul, prb, granted, _ in rows:
            agg = by_window[int((time_ms - start) // WINDOW_MS)][slice_]
            if dl is not None:
                agg["dl"].append(dl)
            if ul is not None:
                agg["ul"].append(ul)
            if granted is not None:
                agg["granted"].append(granted)
            if prb is not None:
                agg["given"].append(prb)
            agg["ues"].add(user)
        name = os.path.relpath(group, folder) if group.startswith(folder) else group
        for window, per_slice in sorted(by_window.items()):
            if (len(per_slice) == len(SLICES) and per_slice["embb"]["dl"]
                    and statistics.mean(per_slice["embb"]["dl"]) > 0):
                windows.append((f"{name}#w{window}", dict(per_slice)))
        if count % 250 == 0:
            print(f"  read {count}/{len(group_keys)} base-station runs, {len(windows)} windows")
    return windows


def summarize(windows):
    """Per window and slice: the mean downlink and uplink rate per user and the PRBs given to the slice."""
    rows = []
    for key, per_slice in windows:
        row = dict(key=key)
        for slice_, agg in per_slice.items():
            granted = statistics.mean(agg["granted"]) if agg["granted"] else None
            given = statistics.mean(agg["given"]) if agg["given"] else None
            load = min(1.0, granted / given) if granted is not None and given else None
            row[slice_] = dict(load=load, dl=statistics.mean(agg["dl"]) if agg["dl"] else None,
                               ul=statistics.mean(agg["ul"]) if agg["ul"] else None, given=given)
        rows.append(row)
    return rows


def make_state(base, row):
    """One network state from one measurement window. Users stay as in the network model (ColO-RAN keeps a fixed
    set of users); each slice's per-user rates are the measured ones; its capacity follows the PRBs it was given."""
    from network_model import UL_CAPACITY_RATIO, UL_RATE_RATIO

    network = json.loads(json.dumps(base))
    ref = base.get("source", {}).get("ref", {})
    n_base_stations, per_prb = ref.get("n_bs", 7), ref.get("dl_per_prb")
    for slice_ in SLICES.values():
        measured = row[slice_]
        state, capacity = network["state"][slice_], network["capacity"][slice_]
        if measured["dl"] is not None:
            state["dl_throughput"] = round(measured["dl"], 4)
            state["ul_throughput"] = round(measured["dl"] * UL_RATE_RATIO[slice_], 4)     # modelled
        if per_prb and measured.get("given"):
            from_prbs = measured["given"] * n_base_stations * per_prb
            # the slice already carries its measured traffic, so its capacity is at least that much: in a few
            # windows the eMBB slice gets more out of its PRBs than the 90th-percentile rate per PRB assumes
            carried = (measured["dl"] or 0.0) * state["active_ues"]
            capacity["dl_mbps"] = round(max(from_prbs, carried), 3)
            capacity["ul_mbps"] = round(capacity["dl_mbps"] * UL_CAPACITY_RATIO[slice_], 3)
    return network


def load_of(network):
    """How loaded the network is: the mean over slices of downlink demand / downlink capacity."""
    ratios = []
    for slice_ in SLICES.values():
        state, capacity = network["state"][slice_], network["capacity"][slice_]
        ratios.append(state["dl_throughput"] * state["active_ues"] / max(capacity["dl_mbps"], 1e-9))
    return statistics.mean(ratios)


def build_states(folder=DEFAULT_DIR, network_path="data/network.json", out="data/network_states.json"):
    """Writes N_STATES network states from ColO-RAN windows, spread evenly from the least to the most loaded."""
    files = fetch(folder)
    base = json.load(open(network_path))
    # a state needs steady traffic on every slice: windows where a slice carries less than MIN_SHARE of its
    # median downlink rate are start-up or idle periods, where a percentage change of the current rate says nothing
    floor = {s: MIN_SHARE * base["state"][s]["dl_throughput"] for s in SLICES.values()}
    rows = [r for r in summarize(read_windows(files, folder=folder))
            if all(r[s]["dl"] is not None and r[s]["dl"] >= floor[s] for s in SLICES.values())]
    if len(rows) < N_STATES:
        raise SystemExit(f"only {len(rows)} usable windows; run inspect() and check the column mapping")
    candidates = [(load_of(network), row, network) for row in rows for network in [make_state(base, row)]]
    candidates.sort(key=lambda c: c[0])
    picks = [candidates[round(i * (len(candidates) - 1) / (N_STATES - 1))] for i in range(N_STATES)]
    states = [dict(id=f"S{i + 1:02d}", hour=row["key"], load=round(load, 4),
                   slice_prb={s: row[s].get("given") for s in SLICES.values()}, network=network)
              for i, (load, row, network) in enumerate(picks)]
    meta = dict(source="ColO-RAN dataset (Polese et al., IEEE TMC 2022), Colosseum srsRAN, GPL-3.0",
                files=len(files), windows=len(rows), window_ms=WINDOW_MS, groups_read=MAX_GROUPS,
                load="mean over slices of downlink demand / downlink capacity")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(meta=meta, states=states), open(out, "w"), indent=1)
    for state in states:
        network = state["network"]
        print(state["id"], f"load {state['load']:.2f}", "PRBs", state["slice_prb"],
              {s: (network["state"][s]["dl_throughput"], network["capacity"][s]["dl_mbps"]) for s in SLICES.values()})
    return states


def _percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def stats(folder=DEFAULT_DIR, max_groups=300):
    """Prints per-slice statistics over a sample of base-station runs."""
    files = fetch(folder)
    groups = per_user_files(files)
    print(f"{len(files)} CSV files, {len(groups)} base-station runs with per-user metrics; reading {max_groups}")
    windows = read_windows(files, max_groups=max_groups, folder=folder)
    print(f"{len(windows)} usable {WINDOW_MS // 1000}-s windows")
    for slice_ in SLICES.values():
        dl = [statistics.mean(a[slice_]["dl"]) for _, a in windows if a[slice_]["dl"]]
        ul = [statistics.mean(a[slice_]["ul"]) for _, a in windows if a[slice_]["ul"]]
        prb = [statistics.mean(a[slice_]["given"]) for _, a in windows if a[slice_]["given"]]
        users = [len(a[slice_]["ues"]) for _, a in windows]
        print(f"\n{slice_}: users per base station median {_percentile(users, .5)}")
        for name, v in (("dl Mbps per UE", dl), ("ul Mbps per UE", ul), ("slice_prb", prb)):
            if v:
                print(f"  {name:15s} p10 {_percentile(v, .1):9.4f}  median {_percentile(v, .5):9.4f}  "
                      f"p90 {_percentile(v, .9):9.4f}  max {max(v):9.4f}")
        seen = sorted({round(statistics.mean(a[slice_]["given"])) for _, a in windows if a[slice_]["given"]})
        print(f"  slice_prb values seen: {seen[:20]}")
    per_prb = [statistics.mean(a["embb"]["dl"]) * len(a["embb"]["ues"]) / statistics.mean(a["embb"]["given"])
               for _, a in windows
               if a["embb"]["dl"] and a["embb"]["given"] and statistics.mean(a["embb"]["given"]) > 0]
    if per_prb:
        print(f"\neMBB downlink Mbps per slice_prb unit: median {_percentile(per_prb, .5):.4f}  "
              f"p90 {_percentile(per_prb, .9):.4f}")


def reference(folder=DEFAULT_DIR, n_base_stations=7):
    """The reference values of the network model, from the whole dataset (medians), for network_model.build.

    dl_per_prb (r): the eMBB slice is saturated (its downlink buffer is full in most reports), so its downlink rate
    per base station divided by its PRBs measures what one PRB carries. The 90th percentile over windows is used
    (what the PRBs carry under good channel conditions), while the current rates use the median."""
    files = fetch(folder)
    windows = read_windows(files, folder=folder)
    print(f"{len(windows)} windows")
    out = dict(n_bs=n_base_stations)
    per_prb, ul_per_prb = [], []
    for slice_ in SLICES.values():
        dl, ul, prb, users = [], [], [], []
        for _, per_slice in windows:
            agg = per_slice[slice_]
            if agg["dl"]:
                dl.append(statistics.mean(agg["dl"]))
            if agg["ul"]:
                ul.append(statistics.mean(agg["ul"]))
            if agg["given"]:
                prb.append(statistics.mean(agg["given"]))
            if agg["ues"]:
                users.append(len(agg["ues"]))
            if slice_ == "embb" and agg["dl"] and agg["given"] and agg["ues"]:
                given = statistics.mean(agg["given"])
                if given > 0:
                    per_prb.append(statistics.mean(agg["dl"]) * len(agg["ues"]) / given)
                    if agg["ul"]:
                        ul_per_prb.append(statistics.mean(agg["ul"]) * len(agg["ues"]) / given)
        out[slice_] = dict(dl=statistics.median(dl) if dl else None, ul=statistics.median(ul) if ul else None,
                           prb=statistics.median(prb) if prb else None,
                           ues=int(round(statistics.median(users))) * n_base_stations if users else None)
    out["dl_per_prb"] = _percentile(per_prb, 0.9)
    out["ul_per_prb"] = _percentile(ul_per_prb, 0.9)
    return out

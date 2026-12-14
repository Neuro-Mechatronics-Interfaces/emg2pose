"""TMSi Poly5 input, preview RMS, and independent-clock checks for face replay."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import struct

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt


@dataclass(frozen=True)
class Poly5Header:
    sample_rate: int
    started: datetime
    names: tuple[str, ...]
    units: tuple[str, ...]
    count: int
    blocks: int
    block_size: int


def _header(stream):
    data = stream.read(217)
    if len(data) != 217:
        raise ValueError("Incomplete Poly5 header")
    raw = struct.unpack("<31sH81phhBHi4xHHHHHHHiHHH64x", data)
    if raw[0] != b"POLY SAMPLE FILEversion 2.03\r\n\x1a" or raw[1] != 203:
        raise ValueError("Unsupported Poly5 header")
    names, units = [], []
    for _ in range(raw[6] // 2):
        signal = stream.read(272)
        if len(signal) != 272:
            raise ValueError("Incomplete Poly5 signal description")
        name, unit, *_ = struct.unpack("<41p4x11pffffH62x", signal[:136])
        names.append(name[5:].decode("ascii"))
        units.append(unit.decode("latin-1"))
    return Poly5Header(raw[3], datetime(*raw[8:11], *raw[12:15]), tuple(names), tuple(units),
                       raw[7], raw[15], raw[16])


def poly5_header(path):
    with Path(path).open("rb") as stream:
        return _header(stream)


def read_poly5(path):
    """Read real samples in storage order without changing recorded channel labels."""
    with Path(path).open("rb") as stream:
        metadata = _header(stream)
        n_channels = len(metadata.names)
        if not metadata.sample_rate or not metadata.block_size or not metadata.blocks or not metadata.count:
            raise ValueError("Poly5 does not contain a nonempty recording")
        if (metadata.count + metadata.block_size - 1)//metadata.block_size != metadata.blocks:
            raise ValueError("Poly5 sample and block counts disagree")
        values = np.empty((metadata.count,n_channels), np.float32)
        for block in range(metadata.blocks):
            first, last = block*metadata.block_size, min((block+1)*metadata.block_size, metadata.count)
            if len(stream.read(86)) != 86:
                raise ValueError("Incomplete Poly5 block header")
            payload = stream.read((last-first)*n_channels*4)
            if len(payload) != (last-first)*n_channels*4:
                raise ValueError("Incomplete Poly5 sample block")
            values[first:last] = np.frombuffer(payload, dtype="<f4").reshape(last-first,n_channels)
    return metadata, values


def centered_rms(samples, rate, output_rate, window_s=.050, band_hz=(20,450)):
    """Compute amplitude-preserving, centered RMS on the independent EMG clock."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or not np.isfinite(samples).all() or not (0 < band_hz[0] < band_hz[1] < rate/2):
        raise ValueError("Finite multichannel samples and a valid band-pass are required")
    if not 0 < output_rate <= rate or window_s <= 0:
        raise ValueError("Output rate and RMS window must be positive")
    filtered = sosfiltfilt(butter(2, band_hz, btype="bandpass", fs=rate, output="sos"), samples, axis=0)
    times = np.arange(0, len(samples)/rate, 1/output_rate)
    starts = np.maximum(0, np.rint((times-window_s/2)*rate).astype(int))
    ends = np.minimum(len(samples), np.rint((times+window_s/2)*rate).astype(int))
    total = np.vstack((np.zeros(samples.shape[1]), np.cumsum(filtered*filtered, axis=0)))
    count = ends-starts
    rms = np.sqrt(np.maximum(0, (total[ends]-total[starts])/np.maximum(count[:,None],1)))
    rms[count == 0] = np.nan
    return times, rms.astype(np.float32)


def blink_clock_check(camera_blink, camera_rate, emg_times, lower_eye_rms, clock_start):
    """Compare optical blink events against bipolar transients without claiming hardware sync."""
    blink = np.asarray(camera_blink, dtype=float)
    emg_times = np.asarray(emg_times, dtype=float)
    rms = np.asarray(lower_eye_rms, dtype=float)
    if (blink.ndim != 1 or emg_times.ndim != 1 or rms.ndim != 2 or not rms.shape[1]
            or len(rms) != len(emg_times) or not np.isfinite(camera_rate) or camera_rate < 3
            or not np.isfinite(clock_start) or not np.isfinite(emg_times).all()
            or np.any(np.diff(emg_times) <= 0) or np.any(rms < 0)):
        raise ValueError("Expected a camera blink series and matching bipolar RMS times")
    time = np.arange(len(blink))/camera_rate
    finite = np.isfinite(blink)
    if finite.sum() < 5 or len(emg_times) < 5 or not np.isfinite(rms).any(axis=1).all():
        return {}
    activity = np.nanmedian(np.where(np.isfinite(rms), rms, np.nan), axis=1)
    blink = np.interp(time, time[finite], blink[finite])
    high = blink-gaussian_filter1d(blink,.20*camera_rate)
    peaks, _ = find_peaks(high, height=.20, prominence=.20, distance=.45*camera_rate)
    log = np.log1p(activity)
    dt = np.median(np.diff(emg_times))
    transient = log-gaussian_filter1d(log,.23/dt)
    offsets = np.arange(clock_start-1.20, clock_start+1.21, 1/camera_rate)
    templates = []
    for p in peaks:
        if not 3.2 <= time[p] <= time[-1]-2 or not .1 < time[p]-offsets[-1] < emg_times[-1]-2:
            continue
        half_window = max(2, round(.32*camera_rate))
        if np.sum(blink[p-half_window:p+half_window+1] > .55) > half_window:
            continue
        half_template = max(1, round(.16*camera_rate))
        local = np.arange(p-half_template,p+half_template+1)
        expected = high[local]
        observed = np.interp(time[local,None]-offsets, emg_times, transient)
        scores = (expected@observed)/(np.linalg.norm(expected)*np.maximum(np.linalg.norm(observed,axis=0),.20))
        templates.append((time[p],scores))
    middle = time[-1]/2
    subsets = {"all":templates, "early":[v for v in templates if v[0]<middle],
               "late":[v for v in templates if v[0]>=middle], "odd":templates[::2], "even":templates[1::2]}
    results = {}
    for key, entries in subsets.items():
        if len(entries) < 2:
            continue
        scores = np.median([value for _,value in entries],axis=0)
        best = int(scores.argmax())
        alt = scores[np.abs(offsets-offsets[best]) >= .22].max()
        results[key] = {"count": len(entries), "offset_s": float(offsets[best]),
                        "score": float(scores[best]), "lead_over_alternative": float(scores[best]-alt)}
    return results

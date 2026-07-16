"""
Power sampling for two edge platforms:
  - Jetson Orin NX: on-board INA3221 sysfs sensor (VDD_IN rail)
  - RTX 3070 Laptop: HWiNFO64 Pro CSV log parser

Sampling interval: 100 ms on both platforms.
The sampler runs in a background thread, launched before each
inference request and joined after the response returns.
"""

import csv
import glob
import os
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import config


# ====================================================================
# Data container
# ====================================================================
@dataclass
class PowerTrace:
    """Time-series of (timestamp_s, power_mW) tuples."""
    samples: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def timestamps(self) -> List[float]:
        return [s[0] for s in self.samples]

    @property
    def powers_mw(self) -> List[float]:
        return [s[1] for s in self.samples]

    @property
    def powers_w(self) -> List[float]:
        return [s[1] / 1000.0 for s in self.samples]

    @property
    def duration_s(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        return self.samples[-1][0] - self.samples[0][0]

    @property
    def mean_power_w(self) -> float:
        if not self.samples:
            return 0.0
        return sum(self.powers_w) / len(self.powers_w)

    def energy_j(self) -> float:
        """Trapezoidal integration of power trace -> energy in Joules."""
        if len(self.samples) < 2:
            return 0.0
        total = 0.0
        for i in range(1, len(self.samples)):
            dt = self.samples[i][0] - self.samples[i - 1][0]
            avg_p = (self.samples[i][1] + self.samples[i - 1][1]) / 2.0
            total += avg_p * dt  # mW * s = mJ
        return total / 1000.0  # -> Joules

    def slice_by_time(self, t_start: float, t_end: float) -> "PowerTrace":
        """Return a sub-trace between absolute timestamps."""
        return PowerTrace(
            samples=[(t, p) for t, p in self.samples if t_start <= t <= t_end]
        )

    def to_csv(self, path: str):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_s", "power_mW"])
            writer.writerows(self.samples)

    @classmethod
    def from_csv(cls, path: str) -> "PowerTrace":
        trace = cls()
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                trace.samples.append(
                    (float(row["timestamp_s"]), float(row["power_mW"]))
                )
        return trace


# ====================================================================
# Jetson Orin NX — INA3221 sysfs sampler
# ====================================================================
class JetsonPowerSampler:
    """
    Reads VDD_IN power from the INA3221 current/voltage monitor
    exposed under /sys/bus/i2c/drivers/ina3221/.

    The INA3221 is a three-channel monitor.  We identify VDD_IN by
    scanning per-channel in*_label files at startup, then read:
      - voltage (mV) from the matching in*_input
      - current (mA) from the matching curr*_input
    Instantaneous power: P = V * I / 1000  (milliwatts).
    """

    def __init__(
        self,
        ina_base: str = "/sys/bus/i2c/drivers/ina3221/",
        target_label: str = "VDD_IN",
        interval_ms: int = 100,
    ):
        self.interval_s = interval_ms / 1000.0
        self._voltage_path: Optional[str] = None
        self._current_path: Optional[str] = None
        self._trace = PowerTrace()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Discover the VDD_IN channel
        self._discover_channel(ina_base, target_label)

    def _discover_channel(self, base: str, label: str):
        """Scan sysfs to find the VDD_IN channel paths."""
        hwmon_dirs = glob.glob(os.path.join(base, "*", "hwmon", "hwmon*"))
        for hwmon in hwmon_dirs:
            # Look for label files
            for label_file in sorted(glob.glob(os.path.join(hwmon, "in*_label"))):
                with open(label_file) as f:
                    content = f.read().strip()
                if content == label:
                    # Derive voltage and current paths
                    prefix = label_file.replace("_label", "")
                    self._voltage_path = prefix + "_input"
                    # Current: replace 'in' with 'curr' in the channel index
                    chan = os.path.basename(prefix)  # e.g. "in1"
                    idx = chan.replace("in", "")
                    self._current_path = os.path.join(
                        hwmon, f"curr{idx}_input"
                    )
                    return
        # Fallback: try tegrastats-based path (newer JetPack)
        alt_paths = glob.glob("/sys/bus/i2c/drivers/ina3221/*/iio:device*/in_power0_input")
        if alt_paths:
            self._voltage_path = alt_paths[0]  # direct power reading
            self._current_path = None
            return
        raise FileNotFoundError(
            f"Could not find INA3221 channel '{label}' under {base}. "
            "Ensure jetson_clocks is active and the sensor is accessible."
        )

    def _read_power_mw(self) -> float:
        """Read instantaneous power in milliwatts."""
        if self._current_path is None and self._voltage_path:
            # Direct power reading path
            with open(self._voltage_path) as f:
                return float(f.read().strip())
        with open(self._voltage_path) as f:
            voltage_mv = float(f.read().strip())
        with open(self._current_path) as f:
            current_ma = float(f.read().strip())
        return voltage_mv * current_ma / 1000.0

    def _sample_loop(self):
        while self._running:
            t = time.monotonic()
            try:
                p = self._read_power_mw()
                self._trace.samples.append((t, p))
            except (OSError, ValueError):
                pass  # transient read failure; skip sample
            elapsed = time.monotonic() - t
            sleep_time = max(0, self.interval_s - elapsed)
            time.sleep(sleep_time)

    def start(self) -> float:
        """Start sampling.  Returns the monotonic start timestamp."""
        self._trace = PowerTrace()
        self._running = True
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return time.monotonic()

    def stop(self) -> PowerTrace:
        """Stop sampling and return the collected trace."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        return self._trace

    def record_idle(self, duration_s: float = 30.0) -> PowerTrace:
        """Record idle-baseline power for the given duration."""
        self.start()
        time.sleep(duration_s)
        return self.stop()


# ====================================================================
# RTX 3070 Laptop — HWiNFO64 Pro CSV parser
# ====================================================================
class HWInfoPowerParser:
    """
    Parses HWiNFO64 Pro CSV log files to extract GPU package power
    traces aligned to inference request timestamps.

    HWiNFO64 logs are produced externally; this class reads the CSV
    after inference completes and extracts the relevant time window.
    """

    def __init__(
        self,
        csv_path: str,
        power_column: str = "GPU Package Power [W]",
        time_column: str = "Time",
        date_column: str = "Date",
    ):
        self.csv_path = csv_path
        self.power_column = power_column
        self.time_column = time_column
        self.date_column = date_column
        self._rows: List[Tuple[float, float]] = []
        self._parse()

    def _parse(self):
        """Parse the full HWiNFO CSV into (epoch_s, power_mW) tuples."""
        import datetime

        with open(self.csv_path, encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    # HWiNFO timestamps: "HH:MM:SS.fff" or full datetime
                    time_str = row[self.time_column].strip()
                    date_str = row.get(self.date_column, "").strip()
                    if date_str:
                        dt = datetime.datetime.strptime(
                            f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S.%f"
                        )
                    else:
                        dt = datetime.datetime.strptime(time_str, "%H:%M:%S.%f")
                    epoch = dt.timestamp()
                    power_w = float(row[self.power_column].strip())
                    self._rows.append((epoch, power_w * 1000.0))  # -> mW
                except (KeyError, ValueError):
                    continue

    def extract_trace(
        self, t_start_epoch: float, t_end_epoch: float
    ) -> PowerTrace:
        """Extract a power trace for a given time window (epoch seconds)."""
        return PowerTrace(
            samples=[(t, p) for t, p in self._rows if t_start_epoch <= t <= t_end_epoch]
        )

    def full_trace(self) -> PowerTrace:
        return PowerTrace(samples=list(self._rows))


# ====================================================================
# Unified sampler (software-based, cross-platform fallback)
# ====================================================================
class SoftwarePowerSampler:
    """
    Software-only power sampler using nvidia-smi for platforms
    where neither INA3221 nor HWiNFO is available (e.g., Linux desktop).
    Falls back to reading /sys/class/hwmon or nvidia-smi.
    """

    def __init__(self, interval_ms: int = 100):
        self.interval_s = interval_ms / 1000.0
        self._trace = PowerTrace()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def _read_power_mw(self) -> float:
        """Read GPU power via nvidia-smi."""
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return float(result.stdout.strip()) * 1000.0  # W -> mW

    def _sample_loop(self):
        while self._running:
            t = time.monotonic()
            try:
                p = self._read_power_mw()
                self._trace.samples.append((t, p))
            except Exception:
                pass
            elapsed = time.monotonic() - t
            time.sleep(max(0, self.interval_s - elapsed))

    def start(self) -> float:
        self._trace = PowerTrace()
        self._running = True
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return time.monotonic()

    def stop(self) -> PowerTrace:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        return self._trace

    def record_idle(self, duration_s: float = 30.0) -> PowerTrace:
        """Record idle-baseline power for the given duration."""
        self.start()
        time.sleep(duration_s)
        return self.stop()


# ====================================================================
# Factory
# ====================================================================
def create_sampler(platform: str):
    """Create the appropriate power sampler for the given platform."""
    cfg = config.PLATFORM_CONFIG[platform]
    if cfg["power_reader"] == "ina3221":
        return JetsonPowerSampler(
            ina_base=cfg.get("ina3221_base", "/sys/bus/i2c/drivers/ina3221/"),
            target_label=cfg["power_signal"],
            interval_ms=cfg["sampling_interval_ms"],
        )
    elif cfg["power_reader"] == "hwinfo":
        # HWiNFO is parsed post-hoc; return a software sampler
        # that can also record live if nvidia-smi is available
        return SoftwarePowerSampler(interval_ms=cfg["sampling_interval_ms"])
    else:
        return SoftwarePowerSampler(interval_ms=cfg["sampling_interval_ms"])

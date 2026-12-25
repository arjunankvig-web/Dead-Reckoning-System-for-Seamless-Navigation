# Speed dead reckoning

"""
SIH GNSS-DENIED SMARTPHONE DEAD-RECKONING PIPELINE

Pipeline:

Raw IMU
   ↓
Hampel filter              -> impulsive spikes / potholes
   ↓
Butterworth low-pass       -> high-frequency vibration
   ↓
Adaptive Kalman            -> time-varying sensor noise
   ↓
AHRS orientation           -> phone attitude estimation
   ↓
Gravity compensation       -> remove 9.81 m/s² gravity
   ↓
Vehicle/world acceleration
   ↓
INS integration            -> dead-reckoned velocity
   ↓
Lightweight 1D CNN         -> learned velocity-error correction
   ↓
Final GNSS+INS output

Important:
- Physical-unit IMU signals are NOT normalized before integration.
- CNN inputs may be normalized internally.
- CNN training uses only GNSS-available training data.
- Tunnel data is kept as the final GNSS-denied test section.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import shutil

from scipy.signal import butter, filtfilt
from collections import deque

np.random.seed(42)


# ==============================================================
# 0. OUTPUT DIRECTORY
# ==============================================================

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUT, exist_ok=True)


# ==============================================================
# 1. CONSTANTS
# ==============================================================

FS = 100.0
DT = 1.0 / FS
G = 9.81

WIN = 100          # 1 second
STRIDE = 50        # 50% overlap


# ==============================================================
# 2. TRUE VEHICLE SPEED
# ==============================================================

def build_true_speed_profile(t):

    kmph = np.zeros_like(t)

    def ramp(t, t0, t1, v0, v1):

        mask = (t >= t0) & (t < t1)

        frac = np.clip(
            (t[mask] - t0) / (t1 - t0),
            0,
            1
        )

        # Smooth transition
        frac = frac * frac * (3 - 2 * frac)

        kmph[mask] = v0 + (v1 - v0) * frac

    ramp(t, 0, 15, 0, 40)
    ramp(t, 15, 60, 40, 45)
    ramp(t, 60, 75, 45, 60)
    ramp(t, 75, 135, 60, 60)
    ramp(t, 135, 160, 60, 20)
    ramp(t, 160, 180, 20, 0)

    # Small natural speed variation
    kmph += 1.5 * np.sin(2 * np.pi * 0.05 * t)

    kmph = np.clip(kmph, 0, None)

    return kmph / 3.6


# ==============================================================
# 3. SYNTHETIC SMARTPHONE IMU
# ==============================================================

def generate_synthetic_imu(duration=180.0):

    n = int(duration * FS)

    t = np.arange(n) / FS

    # ----------------------------------------------------------
    # Vehicle truth
    # ----------------------------------------------------------

    v_true = build_true_speed_profile(t)

    a_vehicle = np.gradient(v_true, DT)

    # Small lateral acceleration
    a_lat = (
        0.3 *
        np.sin(2 * np.pi * 0.03 * t) *
        (v_true > 5)
    )

    # ----------------------------------------------------------
    # Phone orientation
    #
    # Small roll/pitch variations are introduced so that
    # gravity compensation actually matters.
    # ----------------------------------------------------------

    roll_true = (
        np.deg2rad(2.0) *
        np.sin(2 * np.pi * 0.015 * t)
    )

    pitch_true = (
        np.deg2rad(1.5) *
        np.sin(2 * np.pi * 0.011 * t + 0.5)
    )

    yaw_true = (
        0.08 *
        np.sin(2 * np.pi * 0.03 * t + 0.3)
    )

    # ----------------------------------------------------------
    # Angular velocity from orientation derivatives
    # ----------------------------------------------------------

    gx_true = np.gradient(roll_true, DT)
    gy_true = np.gradient(pitch_true, DT)
    gz_true = np.gradient(yaw_true, DT)

    # ----------------------------------------------------------
    # Engine vibration
    # ----------------------------------------------------------

    load_proxy = (
        0.3
        + 0.7 *
        np.clip(
            np.abs(a_vehicle),
            0,
            None
        ) /
        (np.max(np.abs(a_vehicle)) + 1e-6)
        + 0.2 * (v_true > 1)
    )

    engine_freq = (
        22
        + 6 *
        np.sin(2 * np.pi * 0.01 * t)
    )

    engine_x = (
        0.06 *
        load_proxy *
        np.sin(
            2 * np.pi * engine_freq * t + 0.7
        )
    )

    engine_y = (
        0.05 *
        load_proxy *
        np.sin(
            2 * np.pi * engine_freq * t + 1.4
        )
    )

    engine_z = (
        0.18 *
        load_proxy *
        np.sin(
            2 * np.pi * engine_freq * t
        )
    )

    # ----------------------------------------------------------
    # Potholes / impulsive disturbances
    # ----------------------------------------------------------

    pothole_x = np.zeros(n)
    pothole_y = np.zeros(n)
    pothole_z = np.zeros(n)

    n_potholes = np.random.poisson(duration / 18)

    for _ in range(n_potholes):

        idx = np.random.randint(
            int(2 * FS),
            n - int(2 * FS)
        )

        amp = (
            np.random.uniform(3.0, 6.5)
            *
            (1 if v_true[idx] > 3 else 0.3)
        )

        width = np.random.randint(2, 6)

        sign = np.random.choice([-1, 1])

        pothole_z[idx:idx + width] += amp * sign
        pothole_x[idx:idx + width] += 0.3 * amp * sign

    # ----------------------------------------------------------
    # External variable noise
    # ----------------------------------------------------------

    wobble_var = (
        0.02
        +
        0.5 *
        (
            np.sin(
                2 * np.pi * 0.008 * t - 1
            ) > 0.4
        )
    )

    ext_x = np.random.normal(
        0,
        np.sqrt(wobble_var)
    )

    ext_y = np.random.normal(
        0,
        np.sqrt(wobble_var)
    )

    ext_z = np.random.normal(
        0,
        np.sqrt(wobble_var)
    )

    # ----------------------------------------------------------
    # Accelerometer bias
    # ----------------------------------------------------------

    bias_x = 0.03
    bias_y = -0.02
    bias_z = 0.05

    # ----------------------------------------------------------
    # Smartphone accelerometer measurement
    #
    # For this synthetic example, vehicle acceleration is
    # approximately aligned with phone X.
    #
    # Gravity appears on Z.
    # ----------------------------------------------------------

    ax = (
        a_vehicle
        + bias_x
        + engine_x
        + pothole_x
        + ext_x
        + np.random.normal(0, 0.05, n)
    )

    ay = (
        a_lat
        + bias_y
        + engine_y
        + pothole_y
        + ext_y
        + np.random.normal(0, 0.05, n)
    )

    az = (
        G
        + bias_z
        + engine_z
        + pothole_z
        + ext_z
        + np.random.normal(0, 0.05, n)
    )

    # ----------------------------------------------------------
    # Gyroscope
    # ----------------------------------------------------------

    gyro_bias = np.array([
        0.004,
        -0.003,
        0.008
    ])

    gyro_noise = 0.01

    gx = (
        gx_true
        + gyro_bias[0]
        + np.random.normal(0, gyro_noise, n)
    )

    gy = (
        gy_true
        + gyro_bias[1]
        + np.random.normal(0, gyro_noise, n)
    )

    gz = (
        gz_true
        + gyro_bias[2]
        + np.random.normal(0, gyro_noise, n)
    )

    # ----------------------------------------------------------
    # GNSS
    #
    # GNSS unavailable inside tunnel:
    # 90–135 seconds
    # ----------------------------------------------------------

    gnss_mask = ~(
        (t >= 90)
        &
        (t < 135)
    )

    gnss_speed = (
        v_true
        +
        np.random.normal(0, 0.5, n)
    )

    return {
        "t": t,
        "v_true": v_true,
        "a_true": a_vehicle,

        "ax": ax,
        "ay": ay,
        "az": az,

        "gx": gx,
        "gy": gy,
        "gz": gz,

        "gnss_speed": gnss_speed,
        "gnss_mask": gnss_mask
    }


# ==============================================================
# 4. WINDOWING
# ==============================================================

def window_signal(x, win=100, stride=50):

    n = len(x)

    starts = list(
        range(
            0,
            n - win + 1,
            stride
        )
    )

    windows = np.array([
        x[s:s + win]
        for s in starts
    ])

    return windows, starts


# ==============================================================
# 5. HAMPEL FILTER
#
# PURPOSE:
# Remove impulsive outliers.
#
# NOT the main engine-vibration filter.
# ==============================================================

def hampel_filter(
    x,
    window=11,
    n_sigma=2.5
):

    x = x.copy()

    n = len(x)

    k = window // 2

    scale = 1.4826

    for i in range(n):

        lo = max(0, i - k)
        hi = min(n, i + k + 1)

        segment = x[lo:hi]

        median = np.median(segment)

        mad = (
            scale *
            np.median(
                np.abs(segment - median)
            )
        )

        if (
            mad > 1e-9
            and
            abs(x[i] - median)
            > n_sigma * mad
        ):
            x[i] = median

    return x


# ==============================================================
# 6. BUTTERWORTH LOW-PASS FILTER
#
# PURPOSE:
# Remove high-frequency vibration.
#
# Engine vibration in synthetic signal:
# approximately 22–28 Hz
#
# Cutoff = 5 Hz
# ==============================================================

def lowpass(
    x,
    cutoff=5.0,
    fs=FS,
    order=4
):

    b, a = butter(
        order,
        cutoff / (fs / 2),
        btype="low"
    )

    return filtfilt(
        b,
        a,
        x
    )


# ==============================================================
# 7. ADAPTIVE KALMAN FILTER
#
# PURPOSE:
# Handle changing measurement noise.
# ==============================================================

class AdaptiveKalman1D:

    def __init__(
        self,
        q=1e-3,
        r0=0.05,
        innov_win=40
    ):

        self.x = 0.0
        self.P = 1.0

        self.q = q
        self.r = r0

        self.innov = deque(
            maxlen=innov_win
        )

    def step(self, z):

        # Prediction
        x_pred = self.x
        P_pred = self.P + self.q

        # Innovation
        innovation = z - x_pred

        self.innov.append(
            innovation
        )

        # Adapt R
        if len(self.innov) >= 10:

            estimated_r = np.var(
                self.innov
            )

            self.r = max(
                1e-4,
                float(estimated_r)
            )

        # Kalman gain
        S = P_pred + self.r

        K = P_pred / S

        # Update
        self.x = (
            x_pred
            +
            K * innovation
        )

        self.P = (
            (1 - K)
            *
            P_pred
        )

        return self.x


def adaptive_kalman_filter(x):

    kf = AdaptiveKalman1D()

    return np.array([
        kf.step(v)
        for v in x
    ])


# ==============================================================
# 8. QUATERNION FUNCTIONS
#
# Used for orientation estimation.
# ==============================================================

def quat_normalize(q):

    return q / (
        np.linalg.norm(q)
        + 1e-12
    )


def quat_multiply(q1, q2):

    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,

        w1*x2 + x1*w2 + y1*z2 - z1*y2,

        w1*y2 - x1*z2 + y1*w2 + z1*x2,

        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])


def quat_conjugate(q):

    w, x, y, z = q

    return np.array([
        w,
        -x,
        -y,
        -z
    ])


def rotate_vector(q, v):

    qv = np.array([
        0,
        v[0],
        v[1],
        v[2]
    ])

    result = quat_multiply(
        quat_multiply(q, qv),
        quat_conjugate(q)
    )

    return result[1:]


# ==============================================================
# 9. SIMPLE AHRS
#
# Gyroscope:
#   predicts orientation
#
# Accelerometer:
#   corrects roll/pitch using gravity
#
# Yaw is gyro integrated because accelerometer cannot determine
# yaw.
# ==============================================================

def estimate_orientation(
    ax,
    ay,
    az,
    gx,
    gy,
    gz,
    fs=FS
):

    n = len(ax)

    quats = np.zeros(
        (n, 4)
    )

    q = np.array([
        1.0,
        0.0,
        0.0,
        0.0
    ])

    alpha = 0.98

    for i in range(n):

        gyro = np.array([
            gx[i],
            gy[i],
            gz[i]
        ])

        # ------------------------------------------------------
        # Gyroscope quaternion propagation
        # ------------------------------------------------------

        omega = np.array([
            0.0,
            gyro[0],
            gyro[1],
            gyro[2]
        ])

        q_dot = (
            0.5
            *
            quat_multiply(
                q,
                omega
            )
        )

        q_gyro = quat_normalize(
            q + q_dot / fs
        )

        # ------------------------------------------------------
        # Accelerometer attitude estimate
        #
        # Only trust accelerometer when total acceleration is
        # close to gravity.
        # ------------------------------------------------------

        acc = np.array([
            ax[i],
            ay[i],
            az[i]
        ])

        acc_norm = np.linalg.norm(acc)

        if (
            0.85 * G
            <
            acc_norm
            <
            1.15 * G
        ):

            axn, ayn, azn = (
                acc / acc_norm
            )

            roll = np.arctan2(
                ayn,
                azn
            )

            pitch = np.arctan2(
                -axn,
                np.sqrt(
                    ayn**2
                    +
                    azn**2
                )
            )

            # Preserve gyro-integrated yaw.
            if i == 0:
                yaw = 0.0
            else:

                # Extract yaw from previous quaternion
                qw, qx, qy, qz = q_gyro

                yaw = np.arctan2(
                    2 * (
                        qw*qz
                        +
                        qx*qy
                    ),
                    1
                    -
                    2 * (
                        qy*qy
                        +
                        qz*qz
                    )
                )

            cy = np.cos(yaw * 0.5)
            sy = np.sin(yaw * 0.5)

            cp = np.cos(pitch * 0.5)
            sp = np.sin(pitch * 0.5)

            cr = np.cos(roll * 0.5)
            sr = np.sin(roll * 0.5)

            q_acc = np.array([
                cr*cp*cy + sr*sp*sy,
                sr*cp*cy - cr*sp*sy,
                cr*sp*cy + sr*cp*sy,
                cr*cp*sy - sr*sp*cy
            ])

            q = quat_normalize(
                alpha * q_gyro
                +
                (1 - alpha) * q_acc
            )

        else:

            q = q_gyro

        quats[i] = q

    return quats


# ==============================================================
# 10. GRAVITY COMPENSATION
# ==============================================================

def gravity_compensation(
    ax,
    ay,
    az,
    quats
):

    n = len(ax)

    acc_world = np.zeros(
        (n, 3)
    )

    linear_acc = np.zeros(
        (n, 3)
    )

    gravity_world = np.array([
        0.0,
        0.0,
        G
    ])

    for i in range(n):

        acc_body = np.array([
            ax[i],
            ay[i],
            az[i]
        ])

        # Rotate phone/body acceleration
        # into world/vehicle coordinates.
        acc_world[i] = rotate_vector(
            quats[i],
            acc_body
        )

        # Remove gravity
        linear_acc[i] = (
            acc_world[i]
            -
            gravity_world
        )

    return (
        acc_world,
        linear_acc
    )


# ==============================================================
# 11. INS DEAD RECKONING
#
# No GNSS reset is used inside the tunnel.
#
# GNSS is used only outside the tunnel to initialize/correct
# the INS.
# ==============================================================

def dead_reckoning(
    forward_acc,
    gnss_speed,
    gnss_mask,
    dt
):

    n = len(forward_acc)

    speed = np.zeros(n)

    # Initial GNSS value
    speed[0] = gnss_speed[0]

    for i in range(1, n):

        # Physics-based integration
        speed[i] = (
            speed[i - 1]
            +
            forward_acc[i]
            * dt
        )

        # GNSS correction ONLY when available
        if gnss_mask[i]:

            # Small correction rather than hard reset
            speed[i] = (
                0.9 * speed[i]
                +
                0.1 * gnss_speed[i]
            )

        # Vehicle cannot have negative speed
        speed[i] = max(
            0.0,
            speed[i]
        )

    return speed


# ==============================================================
# 12. CNN DATASET
# ==============================================================

def make_cnn_dataset(
    feats,
    gnss_speed,
    dr_speed,
    gnss_mask,
    win=100,
    stride=25
):

    n = feats.shape[1]

    Xs = []
    ys = []
    ends = []
    valid = []

    for s in range(
        0,
        n - win + 1,
        stride
    ):

        e = s + win - 1

        Xs.append(
            feats[:, s:s + win]
        )

        # Error that CNN must learn
        ys.append(
            gnss_speed[e]
            -
            dr_speed[e]
        )

        ends.append(e)

        valid.append(
            gnss_mask[e]
        )

    return (
        np.array(Xs),
        np.array(ys),
        np.array(ends),
        np.array(valid)
    )


# ==============================================================
# 13. LIGHTWEIGHT 1D CNN
# ==============================================================

class Light1DCNN:

    def __init__(
        self,
        in_ch,
        seq_len,
        n_filters=8,
        kernel=5,
        lr=0.05
    ):

        self.k = kernel
        self.f = n_filters
        self.c = in_ch
        self.L = seq_len

        self.out_len = (
            seq_len
            -
            kernel
            +
            1
        )

        self.W = (
            np.random.randn(
                n_filters,
                in_ch,
                kernel
            )
            *
            np.sqrt(
                2.0 /
                (in_ch * kernel)
            )
        )

        self.b = np.zeros(
            n_filters
        )

        self.Wd = (
            np.random.randn(
                n_filters,
                1
            )
            *
            np.sqrt(
                2.0 / n_filters
            )
        )

        self.bd = np.zeros(1)

        self.lr = lr

    def n_params(self):

        return (
            self.W.size
            +
            self.b.size
            +
            self.Wd.size
            +
            self.bd.size
        )

    def _im2col(self, X):

        N = X.shape[0]

        cols = np.zeros(
            (
                N,
                self.out_len,
                self.c,
                self.k
            )
        )

        for i in range(
            self.out_len
        ):

            cols[:, i, :, :] = (
                X[:, :, i:i+self.k]
            )

        return cols.reshape(
            N,
            self.out_len,
            self.c * self.k
        )

    def forward(self, X):

        cols = self._im2col(X)

        Wflat = self.W.reshape(
            self.f,
            -1
        )

        conv = (
            np.einsum(
                'nlk,fk->nlf',
                cols,
                Wflat
            )
            +
            self.b
        )

        relu = np.maximum(
            conv,
            0
        )

        gap = relu.mean(
            axis=1
        )

        out = (
            gap @ self.Wd
            +
            self.bd
        )

        return out, (
            X,
            cols,
            conv,
            relu,
            gap
        )

    def backward(
        self,
        cache,
        dout
    ):

        X, cols, conv, relu, gap = cache

        N = X.shape[0]

        dWd = (
            gap.T @ dout
            / N
        )

        dbd = dout.mean(
            axis=0
        )

        dgap = (
            dout
            @ self.Wd.T
        )

        drelu = (
            np.repeat(
                dgap[:, None, :],
                self.out_len,
                axis=1
            )
            /
            self.out_len
        )

        dconv = (
            drelu
            *
            (conv > 0)
        )

        Wflat = self.W.reshape(
            self.f,
            -1
        )

        dcols = np.einsum(
            'nlf,fk->nlk',
            dconv,
            Wflat
        )

        dWflat = np.einsum(
            'nlf,nlk->fk',
            dconv,
            cols
        ) / N

        dW = dWflat.reshape(
            self.W.shape
        )

        db = (
            dconv.sum(
                axis=(0, 1)
            )
            / N
        )

        self.W -= self.lr * dW
        self.b -= self.lr * db

        self.Wd -= (
            self.lr * dWd
        )

        self.bd -= (
            self.lr * dbd
        )

    def train_step(
        self,
        X,
        y
    ):

        out, cache = self.forward(X)

        err = (
            out
            -
            y.reshape(-1, 1)
        )

        loss = float(
            np.mean(err ** 2)
        )

        self.backward(
            cache,
            # backward() already averages over the batch
            2 * err
        )

        return loss

    def predict(self, X):

        out, _ = self.forward(X)

        return out.ravel()


# ==============================================================
# 14. PLOT FUNCTION
# ==============================================================

def plot_four_signals(
    t,
    signals,
    title,
    filename
):

    names = [
        "Accel X (m/s²)",
        "Accel Y (m/s²)",
        "Accel Z (m/s²)",
        "Gyro Z (rad/s)"
    ]

    fig, axs = plt.subplots(
        4,
        1,
        figsize=(12, 9),
        sharex=True
    )

    for i, (
        ax_,
        sig,
        name
    ) in enumerate(
        zip(
            axs,
            signals,
            names
        )
    ):

        ax_.plot(
            t,
            sig,
            lw=0.6
        )

        ax_.set_ylabel(
            name,
            fontsize=8
        )

        ax_.grid(
            alpha=0.2
        )

        # Tunnel
        ax_.axvspan(
            90,
            135,
            alpha=0.12
        )

    axs[0].set_title(
        title
    )

    axs[-1].set_xlabel(
        "Time (s)"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUT,
            filename
        ),
        dpi=150
    )

    plt.close()


# ==============================================================
# 15. GENERATE DATA
# ==============================================================

data = generate_synthetic_imu()

t = data["t"]

v_true = data["v_true"]

ax = data["ax"]
ay = data["ay"]
az = data["az"]

gx = data["gx"]
gy = data["gy"]
gz = data["gz"]

gnss_speed = data["gnss_speed"]
gnss_mask = data["gnss_mask"]


# ==============================================================
# 16. STEP 1 — WINDOWING
# ==============================================================

ax_windows, _ = window_signal(
    ax,
    WIN,
    STRIDE
)

ay_windows, _ = window_signal(
    ay,
    WIN,
    STRIDE
)

az_windows, _ = window_signal(
    az,
    WIN,
    STRIDE
)

gz_windows, _ = window_signal(
    gz,
    WIN,
    STRIDE
)

print(
    "Window shape:",
    ax_windows.shape
)


# ==============================================================
# 17. STEP 2 — HAMPEL
# ==============================================================

ax_h = hampel_filter(
    ax,
    window=11,
    n_sigma=2.5
)

ay_h = hampel_filter(
    ay,
    window=11,
    n_sigma=2.5
)

az_h = hampel_filter(
    az,
    window=11,
    n_sigma=2.5
)

gx_h = hampel_filter(
    gx,
    window=11,
    n_sigma=2.5
)

gy_h = hampel_filter(
    gy,
    window=11,
    n_sigma=2.5
)

gz_h = hampel_filter(
    gz,
    window=11,
    n_sigma=2.5
)


plot_four_signals(
    t,
    [
        ax_h,
        ay_h,
        az_h,
        gz_h
    ],
    "Step 2 — Hampel Filter",
    "fig3_after_hampel.png"
)


# ==============================================================
# HAMPEL SPIKE-COMPARISON ZOOM
#
# Shows RAW vs HAMPEL output around the strongest raw
# acceleration spike. This makes it easy to verify that the
# Hampel stage is actually removing impulsive outliers.
# ==============================================================

raw_acc_mag = np.sqrt(
    ax**2 +
    ay**2 +
    az**2
)

# Ignore the first/last 1 second when selecting a spike
search_start = int(1 * FS)
search_end = len(t) - int(1 * FS)

spike_idx = (
    search_start
    +
    np.argmax(
        raw_acc_mag[
            search_start:search_end
        ]
    )
)

zoom_half = int(1.0 * FS)

z0 = max(
    0,
    spike_idx - zoom_half
)

z1 = min(
    len(t),
    spike_idx + zoom_half
)

fig, axs = plt.subplots(
    3,
    1,
    figsize=(12, 8),
    sharex=True
)

axs[0].plot(
    t[z0:z1],
    ax[z0:z1],
    label="Raw Accel X",
    lw=0.8
)

axs[0].plot(
    t[z0:z1],
    ax_h[z0:z1],
    label="After Hampel",
    lw=1.0
)

axs[0].set_ylabel("Accel X (m/s²)")
axs[0].legend()
axs[0].grid(alpha=0.2)

axs[1].plot(
    t[z0:z1],
    az[z0:z1],
    label="Raw Accel Z",
    lw=0.8
)

axs[1].plot(
    t[z0:z1],
    az_h[z0:z1],
    label="After Hampel",
    lw=1.0
)

axs[1].set_ylabel("Accel Z (m/s²)")
axs[1].legend()
axs[1].grid(alpha=0.2)

axs[2].plot(
    t[z0:z1],
    raw_acc_mag[z0:z1],
    label="Raw acceleration magnitude",
    lw=0.8
)

hampel_acc_mag = np.sqrt(
    ax_h**2 +
    ay_h**2 +
    az_h**2
)

axs[2].plot(
    t[z0:z1],
    hampel_acc_mag[z0:z1],
    label="After Hampel",
    lw=1.0
)

axs[2].set_xlabel("Time (s)")
axs[2].set_ylabel("|a| (m/s²)")
axs[2].legend()
axs[2].grid(alpha=0.2)

fig.suptitle(
    "Hampel Filter — Strongest Impulsive Spike Comparison"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT,
        "fig3b_hampel_spike_zoom.png"
    ),
    dpi=150
)

plt.close()


# ==============================================================
# 18. STEP 3 — LOW-PASS
# ==============================================================

ax_l = lowpass(
    ax_h,
    cutoff=5
)

ay_l = lowpass(
    ay_h,
    cutoff=5
)

az_l = lowpass(
    az_h,
    cutoff=5
)

gx_l = lowpass(
    gx_h,
    cutoff=5
)

gy_l = lowpass(
    gy_h,
    cutoff=5
)

gz_l = lowpass(
    gz_h,
    cutoff=5
)


plot_four_signals(
    t,
    [
        ax_l,
        ay_l,
        az_l,
        gz_l
    ],
    "Step 3 — 4th Order Butterworth Low-Pass (5 Hz)",
    "fig4_after_lowpass.png"
)


# ==============================================================
# 19. STEP 4 — ADAPTIVE KALMAN
# ==============================================================

ax_k = adaptive_kalman_filter(
    ax_l
)

ay_k = adaptive_kalman_filter(
    ay_l
)

az_k = adaptive_kalman_filter(
    az_l
)

gx_k = adaptive_kalman_filter(
    gx_l
)

gy_k = adaptive_kalman_filter(
    gy_l
)

gz_k = adaptive_kalman_filter(
    gz_l
)


plot_four_signals(
    t,
    [
        ax_k,
        ay_k,
        az_k,
        gz_k
    ],
    "Step 4 — Adaptive Kalman Filter",
    "fig5_after_adaptive_kalman.png"
)


# ==============================================================
# 20. STEP 5 — AHRS ORIENTATION
# ==============================================================

quats = estimate_orientation(
    ax_k,
    ay_k,
    az_k,
    gx_k,
    gy_k,
    gz_k
)


# ==============================================================
# 21. STEP 6 — GRAVITY COMPENSATION
# ==============================================================

acc_world, linear_acc = (
    gravity_compensation(
        ax_k,
        ay_k,
        az_k,
        quats
    )
)


forward_acc = (
    linear_acc[:, 0]
)


# ==============================================================
# 22. PLOT GRAVITY-COMPENSATED ACCELERATION
# ==============================================================

fig, axp = plt.subplots(
    figsize=(12, 5)
)

axp.plot(
    t,
    data["a_true"],
    label="True vehicle acceleration",
    lw=1.2
)

axp.plot(
    t,
    forward_acc,
    label="Estimated forward acceleration",
    lw=0.8
)

axp.axvspan(
    90,
    135,
    alpha=0.15,
    label="GNSS-denied tunnel"
)

axp.set_xlabel(
    "Time (s)"
)

axp.set_ylabel(
    "Acceleration (m/s²)"
)

axp.set_title(
    "Step 6 — Gravity Compensated Forward Acceleration"
)

axp.legend()

axp.grid(
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT,
        "fig6_gravity_compensation.png"
    ),
    dpi=150
)

plt.close()


# ==============================================================
# 23. STEP 7 — DEAD RECKONING
# ==============================================================

dr_speed = dead_reckoning(
    forward_acc,
    gnss_speed,
    gnss_mask,
    DT
)


# ==============================================================
# 24. DRIFT BEFORE CNN
# ==============================================================

tunnel_mask = (
    (t >= 90)
    &
    (t < 135)
)

tunnel_error = (
    dr_speed[tunnel_mask]
    -
    v_true[tunnel_mask]
)

true_distance = np.trapezoid(
    v_true[tunnel_mask],
    dx=DT
)

drift_distance = np.trapezoid(
    np.abs(tunnel_error),
    dx=DT
)

drift_pct_before = (
    100
    *
    drift_distance
    /
    max(true_distance, 1e-9)
)


# ==============================================================
# 25. DEAD RECKONING PLOT
# ==============================================================

fig, axr = plt.subplots(
    figsize=(12, 5)
)

axr.plot(
    t,
    v_true,
    label="True speed",
    lw=1.3
)

axr.plot(
    t,
    dr_speed,
    label="INS dead reckoning",
    lw=1.0
)

axr.plot(
    t[gnss_mask],
    gnss_speed[gnss_mask],
    ".",
    ms=2,
    label="GNSS available"
)

axr.axvspan(
    90,
    135,
    alpha=0.15,
    label="GNSS-denied tunnel"
)

axr.set_xlabel(
    "Time (s)"
)

axr.set_ylabel(
    "Speed (m/s)"
)

axr.set_title(
    "Step 7 — INS Dead-Reckoning Drift"
)

axr.legend(
    fontsize=8
)

axr.grid(
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT,
        "fig7_dead_reckoning.png"
    ),
    dpi=150
)

plt.close()


# ==============================================================
# 26. CNN DATASET
# ==============================================================

feats = np.stack(
    [
        ax_k,
        ay_k,
        az_k,
        gx_k,
        gy_k,
        gz_k
    ],
    axis=0
)


Xs, ys, ends, valid = (
    make_cnn_dataset(
        feats,
        gnss_speed,
        dr_speed,
        gnss_mask,
        win=100,
        stride=25
    )
)


# ==============================================================
# 27. IMPORTANT:
# TRAIN ONLY USING GNSS-AVAILABLE DATA
# =============================================================

train_mask = (
    valid
    &
    (ends < int(90 * FS))
)

test_mask = (
    ends >= int(90 * FS)
) & (
    ends < int(135 * FS)
)


X_train = Xs[train_mask]

y_train = ys[train_mask]


X_test = Xs[test_mask]

test_ends = ends[test_mask]


print()
print(
    "CNN training windows:",
    len(X_train)
)

print(
    "CNN tunnel test windows:",
    len(X_test)
)


# ==============================================================
# 28. NORMALIZE CNN INPUTS
#
# IMPORTANT:
# This normalization is ONLY for CNN.
#
# The physical IMU signal used for integration was NOT
# normalized.
# ==============================================================

mu_x = X_train.mean(
    axis=(0, 2),
    keepdims=True
)

sd_x = (
    X_train.std(
        axis=(0, 2),
        keepdims=True
    )
    +
    1e-8
)

X_train_n = (
    X_train
    -
    mu_x
) / sd_x

X_test_n = (
    X_test
    -
    mu_x
) / sd_x


# Normalize target

mu_y = y_train.mean()

sd_y = (
    y_train.std()
    +
    1e-8
)

y_train_n = (
    y_train
    -
    mu_y
) / sd_y


# ==============================================================
# 29. CREATE CNN
# ==============================================================

cnn = Light1DCNN(
    in_ch=6,
    seq_len=100,
    n_filters=8,
    kernel=5,
    lr=0.05
)


print(
    "CNN parameters:",
    cnn.n_params()
)


# ==============================================================
# 30. TRAIN CNN
# ==============================================================

losses = []

epochs = 250

batch_size = 32

idx_all = np.arange(
    len(X_train_n)
)


for epoch in range(
    epochs
):

    np.random.shuffle(
        idx_all
    )

    epoch_loss = []

    for s in range(
        0,
        len(idx_all),
        batch_size
    ):

        batch_idx = (
            idx_all[
                s:s + batch_size
            ]
        )

        loss = cnn.train_step(
            X_train_n[
                batch_idx
            ],
            y_train_n[
                batch_idx
            ]
        )

        epoch_loss.append(
            loss
        )

    losses.append(
        np.mean(epoch_loss)
    )


# ==============================================================
# 31. TRAINING LOSS PLOT
# ==============================================================

fig, axl = plt.subplots(
    figsize=(8, 4)
)

axl.plot(
    losses
)

axl.set_xlabel(
    "Epoch"
)

axl.set_ylabel(
    "Normalized MSE"
)

axl.set_title(
    "Lightweight 1D CNN Training Loss"
)

axl.grid(
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT,
        "fig8_cnn_training_loss.png"
    ),
    dpi=150
)

plt.close()


# ==============================================================
# 32. CNN PREDICTION
#
# IMPORTANT:
# These predictions are made on the GNSS-denied tunnel.
# ==============================================================

pred_n = cnn.predict(
    X_test_n
)

pred_corr = (
    pred_n * sd_y
    +
    mu_y
)


# ==============================================================
# 33. APPLY CNN CORRECTION
# ==============================================================

dr_speed_corr = dr_speed.copy()

for e, correction in zip(
    test_ends,
    pred_corr
):

    dr_speed_corr[e] = (
        dr_speed[e]
        +
        correction
    )


# Interpolate sparse CNN corrections
# into continuous speed track.

valid_indices = (
    np.concatenate(
        [
            np.where(
                ends < int(90 * FS)
            )[0],
            np.where(
                test_mask
            )[0]
        ]
    )
)


# Safer continuous correction:
correction_signal = np.zeros(
    len(t)
)

for e, correction in zip(
    test_ends,
    pred_corr
):

    correction_signal[e] = correction


# Interpolate only inside tunnel
if len(test_ends) > 1:

    tunnel_correction = np.interp(
        t[tunnel_mask],
        t[test_ends],
        pred_corr
    )

    dr_speed_corr[
        tunnel_mask
    ] = (
        dr_speed[
            tunnel_mask
        ]
        +
        tunnel_correction
    )


# ==============================================================
# 34. FINAL ERROR
# ==============================================================

final_error = (
    dr_speed_corr[
        tunnel_mask
    ]
    -
    v_true[
        tunnel_mask
    ]
)

drift_distance_after = np.trapezoid(
    np.abs(final_error),
    dx=DT
)

drift_pct_after = (
    100
    *
    drift_distance_after
    /
    max(true_distance, 1e-9)
)


# ==============================================================
# 35. FINAL RESULT PLOT
# ==============================================================

fig, axf = plt.subplots(
    figsize=(12, 5)
)

axf.plot(
    t,
    v_true,
    label="True speed",
    lw=1.3
)

axf.plot(
    t,
    dr_speed,
    label="INS dead reckoning",
    lw=0.9
)

axf.plot(
    t,
    dr_speed_corr,
    label="INS + CNN correction",
    lw=1.1
)

axf.axvspan(
    90,
    135,
    alpha=0.15,
    label="GNSS-denied tunnel"
)

axf.set_xlabel(
    "Time (s)"
)

axf.set_ylabel(
    "Speed (m/s)"
)

axf.set_title(
    "Final GNSS-Denied Dead-Reckoning Performance"
)

axf.legend(
    fontsize=8
)

axf.grid(
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT,
        "fig9_final_cnn_correction.png"
    ),
    dpi=150
)

plt.close()


# ==============================================================
# 36. PERFORMANCE METRICS
# ==============================================================

rmse_before = np.sqrt(
    np.mean(
        (
            dr_speed[tunnel_mask]
            -
            v_true[tunnel_mask]
        ) ** 2
    )
)

rmse_after = np.sqrt(
    np.mean(
        (
            dr_speed_corr[tunnel_mask]
            -
            v_true[tunnel_mask]
        ) ** 2
    )
)


mae_before = np.mean(
    np.abs(
        dr_speed[tunnel_mask]
        -
        v_true[tunnel_mask]
    )
)

mae_after = np.mean(
    np.abs(
        dr_speed_corr[tunnel_mask]
        -
        v_true[tunnel_mask]
    )
)


# ==============================================================
# 37. FINAL SUMMARY
# ==============================================================

print()
print("=" * 60)
print("SIH GNSS-DENIED DEAD-RECKONING SUMMARY")
print("=" * 60)

print(
    f"Sampling frequency       : {FS:.1f} Hz"
)

print(
    f"Window size              : {WIN} samples ({WIN/FS:.1f} s)"
)

print(
    f"Window overlap           : 50%"
)

print(
    f"Low-pass cutoff          : 5 Hz"
)

print(
    f"CNN parameters           : {cnn.n_params()}"
)

print(
    f"Tunnel duration          : 45 s"
)

print(
    f"Tunnel true distance     : {true_distance:.2f} m"
)

print()

print(
    f"RMSE before CNN          : {rmse_before:.4f} m/s"
)

print(
    f"RMSE after CNN           : {rmse_after:.4f} m/s"
)

print()

print(
    f"MAE before CNN           : {mae_before:.4f} m/s"
)

print(
    f"MAE after CNN            : {mae_after:.4f} m/s"
)

print()

print(
    f"Integrated drift before  : "
    f"{drift_distance:.2f} m "
    f"({drift_pct_before:.2f}%)"
)

print(
    f"Integrated drift after   : "
    f"{drift_distance_after:.2f} m "
    f"({drift_pct_after:.2f}%)"
)

print()

# When started from ProgramHub, hand it the final plot to display.
hub_output = os.environ.get("PROGRAM_HUB_OUTPUT")
if hub_output:
    shutil.copyfile(
        os.path.join(OUT, "fig9_final_cnn_correction.png"),
        hub_output
    )

print(
    f"Plots saved to: {OUT}"
)

print("=" * 60)
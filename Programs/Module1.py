# Phone sensor calibration
import sys
import time
import csv
import json
import os
import numpy as np
from scipy.spatial.transform import Rotation as R

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QFrame, QGridLayout, QTextEdit, QSplitter,
    QFileDialog, QMessageBox
)
from PyQt5.QtCore import QTimer, Qt
import pyqtgraph as pg


# ==========================================
# 1. SYNTHETIC SENSOR DATA GENERATOR
# ==========================================
class SensorGenerator:
    """
    Generates realistic, internally correlated IMU data based on physical vehicle dynamics,
    gravity, and smartphone-to-vehicle spatial alignment.
    """
    def __init__(self, sample_rate_hz=50.0):
        self.dt = 1.0 / sample_rate_hz
        self.t = 0.0

        # Physical constants
        self.g = 9.81

        # Current mounting angles relative to vehicle frame (roll, pitch, yaw in degrees)
        self.phone_mount_euler = np.array([15.0, 10.0, 45.0]) 
        self.slip_offset = np.array([0.0, 0.0, 0.0])

        # Noise characteristics
        self.acc_noise_std = 0.05
        self.gyro_noise_std = 0.01

        # Dynamic state
        self.v_x = 0.0 # Vehicle forward speed (m/s)
        self.pulse_history = [0.0, 0.0]
        self.last_drop_bucket = 0

    def reset(self):
        self.t = 0.0
        self.v_x = 0.0
        self.slip_offset = np.array([0.0, 0.0, 0.0])
        self.pulse_history = [0.0, 0.0]
        self.last_drop_bucket = 0

    def get_rotation_matrix(self):
        total_euler = self.phone_mount_euler + self.slip_offset
        return R.from_euler('xyz', total_euler, degrees=True).as_matrix()

    def generate_step(self, scenario):
        self.t += self.dt

        # Base Vehicle Dynamics Frame (X: Right, Y: Forward, Z: Up)
        a_veh = np.array([0.0, 0.0, 0.0])
        w_veh = np.array([0.0, 0.0, 0.0])

        # State updates based on scenario
        if scenario == "Stationary":
            self.v_x = 0.0
            
        elif scenario == "Cruise":
            self.v_x = 20.0 # ~72 km/h
            a_veh += np.array([0.0, 0.05 * np.sin(2 * np.pi * 0.2 * self.t), 0.0])

        elif scenario == "Accelerate":
            self.v_x = min(40.0, self.v_x + 2.5 * self.dt)
            a_veh += np.array([0.0, 2.5, 0.0])

        elif scenario == "Normal Brake":
            self.v_x = max(0.0, self.v_x - 3.0 * self.dt)
            a_veh += np.array([0.0, -3.0, 0.0])

        elif scenario == "Emergency Brake":
            self.v_x = max(0.0, self.v_x - 8.5 * self.dt)
            a_veh += np.array([0.0, -8.5, 0.0])

        elif scenario == "Pothole":
            pulse = np.exp(-((self.t % 2.0 - 0.5) ** 2) / 0.005)
            delayed_pulse = self.pulse_history.pop(0)
            self.pulse_history.append(float(pulse))
            a_veh += np.array([0.0, 0.0, -12.0 * pulse + 6.0 * delayed_pulse])

        elif scenario == "Bump":
            pulse = np.sin(2 * np.pi * 3.0 * self.t) if (self.t % 2.0 < 0.33) else 0.0
            a_veh += np.array([0.0, 0.0, 8.0 * pulse])

        elif scenario == "Dip":
            pulse = np.sin(2 * np.pi * 1.5 * self.t) if (self.t % 2.5 < 0.66) else 0.0
            a_veh += np.array([0.0, 0.0, -5.0 * pulse])

        elif scenario == "Turn Left":
            self.v_x = 15.0
            yaw_rate = 0.25 # rad/s
            centripetal_acc = self.v_x * yaw_rate
            a_veh += np.array([-centripetal_acc, 0.0, 0.0])
            w_veh += np.array([0.0, 0.0, yaw_rate])

        elif scenario == "Turn Right":
            self.v_x = 15.0
            yaw_rate = -0.25 # rad/s
            centripetal_acc = self.v_x * yaw_rate
            a_veh += np.array([-centripetal_acc, 0.0, 0.0])
            w_veh += np.array([0.0, 0.0, yaw_rate])

        elif scenario == "Phone Slip":
            self.slip_offset += np.array([0.2, -0.1, 0.3])

        elif scenario == "Phone Drop/Reorientation":
            drop_bucket = int(self.t * 10) // 50
            if drop_bucket > 0 and drop_bucket != self.last_drop_bucket:
                self.slip_offset += np.array([25.0, -15.0, 40.0])
                self.last_drop_bucket = drop_bucket

        # Gravity reaction
        acc_total_veh = a_veh + np.array([0.0, 0.0, self.g])

        # Transform Vehicle -> Phone Frame
        R_v2p = self.get_rotation_matrix()
        acc_phone = R_v2p @ acc_total_veh
        gyro_phone = R_v2p @ w_veh

        # Chassis suspension coupling
        suspension_pitch = -0.05 * a_veh[1]
        suspension_roll = 0.05 * a_veh[0]
        R_susp = R.from_euler('xy', [suspension_roll, suspension_pitch]).as_matrix()
        acc_phone = R_susp @ acc_phone

        # Noise
        acc_phone += np.random.normal(0, self.acc_noise_std, size=3)
        gyro_phone += np.random.normal(0, self.gyro_noise_std, size=3)

        return acc_phone, gyro_phone, self.v_x, self.t


# ==========================================
# 2. MODULE 1 ALGORITHM ENGINE
# ==========================================
class Module1Engine:
    """
    Processes raw IMU data: static calibration, filtering,
    Phone-to-Vehicle transformation matrix estimation, and slip detection.
    """
    def __init__(self, sample_rate_hz=50.0):
        self.dt = 1.0 / sample_rate_hz
        
        self.static_samples = []
        self.is_calibrated = False
        self.is_aligned = False
        self.slip_detected = False
        
        self.acc_lpf = np.array([0.0, 0.0, 0.0])
        self.alpha_lpf = 0.1

        self.slip_acc_diff_thresh = 2.5

        # Estimated Transformation Matrix (Phone -> Vehicle)
        self.R_p2v = np.eye(3)
        self.last_stable_acc = np.array([0.0, 0.0, 9.81])

    def process(self, acc, gyro, gnss_active):
        self.acc_lpf = self.alpha_lpf * acc + (1 - self.alpha_lpf) * self.acc_lpf
        
        acc_mag = np.linalg.norm(acc)
        is_stationary = abs(acc_mag - 9.81) < 0.18 and np.linalg.norm(gyro) < 0.08

        # Static Calibration Phase
        if is_stationary and not self.is_calibrated:
            self.static_samples.append(acc)
            if len(self.static_samples) > 50:
                mean_g = np.mean(self.static_samples, axis=0)
                z_p = mean_g / np.linalg.norm(mean_g)
                z_v = np.array([0.0, 0.0, 1.0])
                
                v = np.cross(z_p, z_v)
                s = np.linalg.norm(v)
                c = np.dot(z_p, z_v)
                
                if s > 1e-5:
                    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                    self.R_p2v = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))

                self.is_calibrated = True
                self.last_stable_acc = mean_g
        
        # Alignment Phase
        if self.is_calibrated and not self.is_aligned and not is_stationary:
            acc_veh_frame = self.R_p2v @ acc
            if abs(acc_veh_frame[1]) > 1.2:
                self.is_aligned = True

        # Slip Detection
        if self.is_calibrated:
            diff = np.linalg.norm(self.acc_lpf - self.last_stable_acc)
            if is_stationary and diff > self.slip_acc_diff_thresh:
                self.slip_detected = True
                self.is_aligned = False
                self.is_calibrated = False
                self.static_samples = []
            elif not is_stationary:
                self.last_stable_acc = self.acc_lpf

        acc_veh = self.R_p2v @ acc
        gyro_veh = self.R_p2v @ gyro

        return {
            "acc_veh": acc_veh,
            "gyro_veh": gyro_veh,
            "is_stationary": is_stationary,
            "calibrated": self.is_calibrated,
            "aligned": self.is_aligned,
            "slip": self.slip_detected,
            "R_p2v": self.R_p2v
        }

    def reset(self):
        self.static_samples = []
        self.is_calibrated = False
        self.is_aligned = False
        self.slip_detected = False
        self.acc_lpf = np.array([0.0, 0.0, 0.0])
        self.R_p2v = np.eye(3)
        self.last_stable_acc = np.array([0.0, 0.0, 9.81])


# ==========================================
# 3. WINDOW 1: INDIVIDUAL COMPONENT PLOTS
# ==========================================
class GraphWindow(QMainWindow):
    """
    UI Window 1: Displays 6 individual subplots for each axis component 
    (Acc X, Acc Y, Acc Z, Gyro X, Gyro Y, Gyro Z).
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("UI 1: Individual Component Sensor Graphs (Module 1 POC)")
        self.resize(950, 750)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        self.win = pg.GraphicsLayoutWidget(show=True)
        layout.addWidget(self.win)

        # Create 6 individual component subplots
        self.p_ax = self.win.addPlot(title="Acc X (Lateral - m/s²)")
        self.p_ay = self.win.addPlot(title="Acc Y (Longitudinal - m/s²)")
        self.p_az = self.win.addPlot(title="Acc Z (Vertical - m/s²)")
        
        self.win.nextRow()

        self.p_gx = self.win.addPlot(title="Gyro X (Pitch Rate - rad/s)")
        self.p_gy = self.win.addPlot(title="Gyro Y (Roll Rate - rad/s)")
        self.p_gz = self.win.addPlot(title="Gyro Z (Yaw Rate - rad/s)")

        # Curves
        self.curve_ax = self.p_ax.plot(pen=pg.mkPen('#ff4d4d', width=2))
        self.curve_ay = self.p_ay.plot(pen=pg.mkPen('#33cc33', width=2))
        self.curve_az = self.p_az.plot(pen=pg.mkPen('#3399ff', width=2))

        self.curve_gx = self.p_gx.plot(pen=pg.mkPen('#ff9933', width=2))
        self.curve_gy = self.p_gy.plot(pen=pg.mkPen('#cc66ff', width=2))
        self.curve_gz = self.p_gz.plot(pen=pg.mkPen('#00ffff', width=2))

        # Enable grids across all subplots
        for p in [self.p_ax, self.p_ay, self.p_az, self.p_gx, self.p_gy, self.p_gz]:
            p.showGrid(x=True, y=True)

        # Buffers
        self.buf_size = 200
        self.ax_data = np.zeros(self.buf_size)
        self.ay_data = np.zeros(self.buf_size)
        self.az_data = np.zeros(self.buf_size)
        self.gx_data = np.zeros(self.buf_size)
        self.gy_data = np.zeros(self.buf_size)
        self.gz_data = np.zeros(self.buf_size)

    def update_plots(self, acc_v, gyro_v):
        self.ax_data = np.roll(self.ax_data, -1); self.ax_data[-1] = acc_v[0]
        self.ay_data = np.roll(self.ay_data, -1); self.ay_data[-1] = acc_v[1]
        self.az_data = np.roll(self.az_data, -1); self.az_data[-1] = acc_v[2]

        self.gx_data = np.roll(self.gx_data, -1); self.gx_data[-1] = gyro_v[0]
        self.gy_data = np.roll(self.gy_data, -1); self.gy_data[-1] = gyro_v[1]
        self.gz_data = np.roll(self.gz_data, -1); self.gz_data[-1] = gyro_v[2]

        self.curve_ax.setData(self.ax_data)
        self.curve_ay.setData(self.ay_data)
        self.curve_az.setData(self.az_data)

        self.curve_gx.setData(self.gx_data)
        self.curve_gy.setData(self.gy_data)
        self.curve_gz.setData(self.gz_data)


# ==========================================
# 4. WINDOW 2: DASHBOARD, DISTURBANCES & READINGS
# ==========================================
class DashboardWindow(QMainWindow):
    """
    UI Window 2: Dashboard controls, disturbance monitor, terminal logging with
    3x3 Transformation Matrix output, and CSV exporter.
    """
    def __init__(self, generator, engine, graph_win):
        super().__init__()
        self.gen = generator
        self.engine = engine
        self.graph_win = graph_win

        self.setWindowTitle("UI 2: Main Dashboard, Disturbances & Terminal Readings")
        self.resize(1100, 780)

        self.gnss_denied = False
        self.is_paused = False
        self.data_records = []

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # Left Container: Controls & Status Panel
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        scen_group = QFrame()
        scen_group.setFrameStyle(QFrame.StyledPanel)
        scen_layout = QGridLayout(scen_group)
        scen_layout.addWidget(QLabel("<b>SCENARIO CONTROLS</b>"), 0, 0, 1, 2)

        self.scenarios = [
            "Stationary", "Cruise", "Accelerate", "Normal Brake", 
            "Emergency Brake", "Pothole", "Bump", "Dip", 
            "Turn Left", "Turn Right", "Phone Slip", "Phone Drop/Reorientation"
        ]

        self.current_scenario = "Stationary"
        row, col = 1, 0
        for scen in self.scenarios:
            btn = QPushButton(scen)
            btn.clicked.connect(lambda checked, s=scen: self.set_scenario(s))
            scen_layout.addWidget(btn, row, col)
            col += 1
            if col > 1:
                col = 0
                row += 1

        left_layout.addWidget(scen_group)

        ctrl_layout = QGridLayout()
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.clicked.connect(self.reset_system)
        self.btn_gnss = QPushButton("Toggle GNSS Blackout")
        self.btn_gnss.clicked.connect(self.toggle_gnss)
        
        self.btn_save = QPushButton("Save Data (CSV)")
        self.btn_save.setStyleSheet("background-color: #2b5b84; color: white; font-weight: bold;")
        self.btn_save.clicked.connect(self.save_data_to_csv)

        ctrl_layout.addWidget(self.btn_pause, 0, 0)
        ctrl_layout.addWidget(self.btn_reset, 0, 1)
        ctrl_layout.addWidget(self.btn_gnss, 1, 0, 1, 2)
        ctrl_layout.addWidget(self.btn_save, 2, 0, 1, 2)

        ctrl_layout.addWidget(QLabel("Simulation Speed:"), 3, 0)
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(10, 100)
        self.slider_speed.setValue(50)
        self.slider_speed.valueChanged.connect(self.update_speed)
        ctrl_layout.addWidget(self.slider_speed, 3, 1)

        left_layout.addLayout(ctrl_layout)

        # Status Panel
        status_box = QFrame()
        status_box.setFrameStyle(QFrame.Box)
        status_layout = QGridLayout(status_box)

        status_layout.addWidget(QLabel("<b>SYSTEM STATUS</b>"), 0, 0, 1, 2)
        status_layout.addWidget(QLabel("Current Scenario:"), 1, 0)
        self.lbl_scen = QLabel("Stationary")
        status_layout.addWidget(self.lbl_scen, 1, 1)

        status_layout.addWidget(QLabel("GNSS Status:"), 2, 0)
        self.lbl_gnss = QLabel("ACTIVE")
        self.lbl_gnss.setStyleSheet("color: green; font-weight: bold;")
        status_layout.addWidget(self.lbl_gnss, 2, 1)

        status_layout.addWidget(QLabel("Calibration Status:"), 3, 0)
        self.lbl_calib = QLabel("NOT CALIBRATED")
        self.lbl_calib.setStyleSheet("color: red;")
        status_layout.addWidget(self.lbl_calib, 3, 1)

        status_layout.addWidget(QLabel("Alignment Status:"), 4, 0)
        self.lbl_align = QLabel("NOT ALIGNED")
        self.lbl_align.setStyleSheet("color: red;")
        status_layout.addWidget(self.lbl_align, 4, 1)

        status_layout.addWidget(QLabel("Phone Slip Status:"), 5, 0)
        self.lbl_slip = QLabel("NORMAL")
        self.lbl_slip.setStyleSheet("color: green;")
        status_layout.addWidget(self.lbl_slip, 5, 1)

        left_layout.addWidget(status_box)
        splitter.addWidget(left_panel)

        # Right Container
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        self.win_dist = pg.GraphicsLayoutWidget()
        right_layout.addWidget(self.win_dist)

        self.p_dist = self.win_dist.addPlot(title="Graph Disturbance Profile (Vibration & Transient Impulse)")
        self.p_dist.showGrid(x=True, y=True)
        self.curve_dist = self.p_dist.plot(pen=pg.mkPen('y', width=2))
        self.dist_data = np.zeros(200)

        right_layout.addWidget(QLabel("<b>REAL-TIME SENSOR READINGS & R_p2v CONSOLE</b>"))
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setStyleSheet("background-color: #1e1e1e; color: #00ff00; font-family: Consolas, Monospace;")
        right_layout.addWidget(self.console)

        splitter.addWidget(right_panel)

        self.timer = QTimer()
        self.timer.timeout.connect(self.simulation_step)
        self.timer.start(20)

    def set_scenario(self, scenario_name):
        self.current_scenario = scenario_name
        self.lbl_scen.setText(scenario_name)

    def toggle_pause(self):
        self.is_paused = not self.is_paused
        self.btn_pause.setText("Resume" if self.is_paused else "Pause")

    def toggle_gnss(self):
        self.gnss_denied = not self.gnss_denied
        if self.gnss_denied:
            self.lbl_gnss.setText("DENIED / BLACKOUT")
            self.lbl_gnss.setStyleSheet("color: red; font-weight: bold;")
        else:
            self.lbl_gnss.setText("ACTIVE")
            self.lbl_gnss.setStyleSheet("color: green; font-weight: bold;")

    def update_speed(self, value):
        interval = max(5, int(1000 / value))
        self.timer.setInterval(interval)

    def reset_system(self):
        self.engine.reset()
        self.gen.reset()
        self.current_scenario = "Stationary"
        self.lbl_scen.setText("Stationary")
        self.lbl_calib.setText("NOT CALIBRATED")
        self.lbl_calib.setStyleSheet("color: red;")
        self.lbl_align.setText("NOT ALIGNED")
        self.lbl_align.setStyleSheet("color: red;")
        self.lbl_slip.setText("NORMAL")
        self.lbl_slip.setStyleSheet("color: green;")
        self.data_records.clear()

    def save_data_to_csv(self):
        if not self.data_records:
            QMessageBox.warning(self, "No Data", "There is no sensor data recorded yet to save.")
            return

        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(
            self, 
            "Save Sensor Data CSV", 
            f"imu_poc_data_{int(time.time())}.csv", 
            "CSV Files (*.csv);;All Files (*)", 
            options=options
        )

        if file_path:
            try:
                fieldnames = [
                    "timestamp_s", "scenario_label", "gnss_status", 
                    "raw_acc_x_phone", "raw_acc_y_phone", "raw_acc_z_phone",
                    "raw_gyro_x_phone", "raw_gyro_y_phone", "raw_gyro_z_phone",
                    "calib_acc_x_veh", "calib_acc_y_veh", "calib_acc_z_veh",
                    "calib_gyro_x_veh", "calib_gyro_y_veh", "calib_gyro_z_veh",
                    "vehicle_speed_kmh", "disturbance_magnitude",
                    "is_calibrated", "is_aligned", "phone_slip_detected"
                ]

                with open(file_path, mode='w', newline='') as csv_file:
                    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(self.data_records)

                QMessageBox.information(self, "Success", f"Data successfully saved with labels to:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save data: {str(e)}")

    def simulation_step(self):
        if self.is_paused:
            return

        # 1. Generate Synthetic Sensor Data
        raw_acc, raw_gyro, speed, timestamp = self.gen.generate_step(self.current_scenario)

        # 2. Module 1 Processing
        res = self.engine.process(raw_acc, raw_gyro, not self.gnss_denied)
        R_p2v = res["R_p2v"]

        # 3. Calculate Shock/Disturbance Metric
        disturbance_mag = np.linalg.norm(raw_acc - np.array([0, 0, 9.81])) + np.linalg.norm(raw_gyro) * 5.0
        self.dist_data = np.roll(self.dist_data, -1)
        self.dist_data[-1] = disturbance_mag
        self.curve_dist.setData(self.dist_data)

        # 4. Record Entry
        record = {
            "timestamp_s": round(timestamp, 3),
            "scenario_label": self.current_scenario,
            "gnss_status": "DENIED" if self.gnss_denied else "ACTIVE",
            "raw_acc_x_phone": round(raw_acc[0], 4),
            "raw_acc_y_phone": round(raw_acc[1], 4),
            "raw_acc_z_phone": round(raw_acc[2], 4),
            "raw_gyro_x_phone": round(raw_gyro[0], 4),
            "raw_gyro_y_phone": round(raw_gyro[1], 4),
            "raw_gyro_z_phone": round(raw_gyro[2], 4),
            "calib_acc_x_veh": round(res["acc_veh"][0], 4),
            "calib_acc_y_veh": round(res["acc_veh"][1], 4),
            "calib_acc_z_veh": round(res["acc_veh"][2], 4),
            "calib_gyro_x_veh": round(res["gyro_veh"][0], 4),
            "calib_gyro_y_veh": round(res["gyro_veh"][1], 4),
            "calib_gyro_z_veh": round(res["gyro_veh"][2], 4),
            "vehicle_speed_kmh": round(speed * 3.6, 2),
            "disturbance_magnitude": round(disturbance_mag, 4),
            "is_calibrated": res["calibrated"],
            "is_aligned": res["aligned"],
            "phone_slip_detected": res["slip"]
        }
        self.data_records.append(record)

        # 5. Update UI 1 Individual Component Plots
        self.graph_win.update_plots(res["acc_veh"], res["gyro_veh"])

        # 6. Update Status Indicators
        if res["calibrated"]:
            self.lbl_calib.setText("CALIBRATED")
            self.lbl_calib.setStyleSheet("color: green; font-weight: bold;")
        else:
            self.lbl_calib.setText("CALIBRATING...")
            self.lbl_calib.setStyleSheet("color: orange;")

        if res["aligned"]:
            self.lbl_align.setText("ALIGNED")
            self.lbl_align.setStyleSheet("color: green; font-weight: bold;")
        else:
            self.lbl_align.setText("NOT ALIGNED")
            self.lbl_align.setStyleSheet("color: red;")

        if res["slip"]:
            self.lbl_slip.setText("SLIP / REORIENTATION DETECTED!")
            self.lbl_slip.setStyleSheet("color: red; font-weight: bold;")

        # 7. Format Terminal & Console String (including 3x3 Transformation Matrix)
        r_str = (
            f"  TRANSFORMATION MATRIX R_p2v:\n"
            f"    [{R_p2v[0,0]:+7.4f}, {R_p2v[0,1]:+7.4f}, {R_p2v[0,2]:+7.4f}]\n"
            f"    [{R_p2v[1,0]:+7.4f}, {R_p2v[1,1]:+7.4f}, {R_p2v[1,2]:+7.4f}]\n"
            f"    [{R_p2v[2,0]:+7.4f}, {R_p2v[2,1]:+7.4f}, {R_p2v[2,2]:+7.4f}]"
        )

        log_str = (
            f"[{time.strftime('%H:%M:%S')}] Scenario: {self.current_scenario:<15} | Speed: {speed*3.6:5.1f} km/h\n"
            f"  RAW ACC (Phone) : X={raw_acc[0]:+6.2f}, Y={raw_acc[1]:+6.2f}, Z={raw_acc[2]:+6.2f} m/s²\n"
            f"  RAW GYRO(Phone) : X={raw_gyro[0]:+6.2f}, Y={raw_gyro[1]:+6.2f}, Z={raw_gyro[2]:+6.2f} rad/s\n"
            f"  CALIB ACC(Veh)  : X={res['acc_veh'][0]:+6.2f}, Y={res['acc_veh'][1]:+6.2f}, Z={res['acc_veh'][2]:+6.2f} m/s²\n"
            f"{r_str}\n"
            f"--------------------------------------------------------------------------------"
        )

        self.console.append(log_str)
        print(log_str)


# ==========================================
# 5. ENTRY POINT
# ==========================================
def web_main():
    scenario = os.environ.get("PROGRAM_HUB_SCENARIO", "Stationary")
    gnss_active = os.environ.get("PROGRAM_HUB_GNSS", "1") == "1"
    generator = SensorGenerator()
    engine = Module1Engine()
    samples = []

    # The engine can only calibrate while the vehicle is still, so start with a
    # stationary phase. Without it, moving scenarios never calibrate or align.
    for _ in range(75):
        acc, gyro, _, _ = generator.generate_step("Stationary")
        engine.process(acc, gyro, gnss_active)

    # Long enough to include the first phone drop, 5 seconds in.
    for _ in range(300):
        acc, gyro, speed, timestamp = generator.generate_step(scenario)
        result = engine.process(acc, gyro, gnss_active)
        samples.append({
            "time": round(timestamp, 3),
            "acc": [round(float(value), 4) for value in result["acc_veh"]],
            "gyro": [round(float(value), 4) for value in result["gyro_veh"]],
            "speed": round(float(speed * 3.6), 2),
        })

    print("PROGRAM_HUB_RESULT:" + json.dumps({
        "scenario": scenario,
        "samples": samples,
        "calibrated": engine.is_calibrated,
        "aligned": engine.is_aligned,
        "slip": engine.slip_detected,
        "gnss_active": gnss_active,
        "matrix": engine.R_p2v.tolist(),
    }))


def main():
    app = QApplication(sys.argv)

    generator = SensorGenerator()
    engine = Module1Engine()

    win_graph = GraphWindow()
    win_graph.show()

    win_dash = DashboardWindow(generator, engine, win_graph)
    win_dash.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    if "PROGRAM_HUB_WEB" in os.environ:
        web_main()
    else:
        main()
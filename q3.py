import numpy as np
import matplotlib.pyplot as plt
import control as ct


# --- System Parameters (from Assignment 1 Submission) ---
# Inertia, Damping, Stiffness, and Input Gain
J1, J2, J3 = 0.0025, 0.0018, 0.0018
b1, b2, b3 = 0.0023, 0.0002, 0.0001
k1, k2 = 2.7, 2.6
C = 0.1


# --- Calculated P-Controller Gain (for PM = 60 deg) ---
# Kp found in Q3 analysis: Kp = 1/|G(j*0.246)|
Kp = 0.007384


# --- 1. Full Order Model Construction: G(s) (Input to Theta3 Position) ---
# State vector x = [theta1, theta1_dot, theta2, theta2_dot, theta3, theta3_dot]


# A matrix construction (x_dot = Ax + Bu)
A = np.zeros((6, 6))
A[0, 1] = 1; A[2, 3] = 1; A[4, 5] = 1 # Kinematic relationships


M = np.diag([J1, J2, J3])
K_mat = np.array([
   [k1, -k1, 0],
   [-k1, k1+k2, -k2],
   [0, -k2, k2]
])
B_damp_mat = np.diag([b1, b2, b3])


Minv = np.linalg.inv(M)
A[1::2, 0::2] = -Minv @ K_mat
A[1::2, 1::2] = -Minv @ B_damp_mat


# B matrix (Input Torque to Disk 1)
B = np.zeros((6, 1))
B[1] = C / J1


# C matrix: Output is Theta3 Position (Index 4)
C_pos = np.array([[0, 0, 0, 0, 1, 0]])
D_mat = np.array([[0]])


# Full System G(s)
G_s = ct.ss(A, B, C_pos, D_mat)


# --- 2. Open-Loop System L(s) = Kp * G(s) ---
L_s = Kp * G_s


# --- 3. Closed-Loop System T(s) = L(s) / (1 + L(s)) ---
T_s = ct.feedback(L_s, 1)


# --- 4. Plotting Setup ---
# Frequency range from 0.01 rad/s (low-freq behavior) up to 100 rad/s (to capture resonances)
omega = np.logspace(-2, 2, 500)


# Calculate Bode data for Open-Loop (L(s))
mag_L, phase_L, _ = ct.bode_plot(L_s, omega, plot=False)


# Calculate Bode data for Closed-Loop (T(s))
mag_T, phase_T, _ = ct.bode_plot(T_s, omega, plot=False)


# --- 5. Generate Bode Plot for L(s) ---
fig, (ax_mag, ax_phase) = plt.subplots(2, 1, sharex=True, figsize=(10, 8))


# Magnitude Plot
ax_mag.semilogx(omega, 20 * np.log10(mag_L), 'b', linewidth=2, label=r'$L(s) = K_p G(s)$')
ax_mag.axhline(0, color='gray', linestyle='--')
ax_mag.axvline(0.246, color='r', linestyle=':', label=r'$\omega_c \approx 0.246$ rad/s')
ax_mag.set_ylabel('Magnitude (dB)')
ax_mag.set_title('Bode Plot of Open-Loop System $L(s) = K_p G(s)$')
ax_mag.legend()
ax_mag.grid(True, which="both", ls="-")


# Phase Plot
phase_deg_L = np.rad2deg(phase_L)
ax_phase.semilogx(omega, phase_deg_L, 'b', linewidth=2)
ax_phase.axhline(-180, color='gray', linestyle='--')
ax_phase.axhline(-120, color='r', linestyle=':', label=r'Target Phase Margin: $60^\circ$')
ax_phase.axvline(0.246, color='r', linestyle=':')
ax_phase.set_xlabel('Frequency (rad/s)')
ax_phase.set_ylabel('Phase (degrees)')
ax_phase.set_yticks([-270, -225, -180, -135, -90, -45])
ax_phase.legend()
ax_phase.grid(True, which="both", ls="-")
plt.tight_layout()


# --- 6. Generate Magnitude Plot for T(s) (Bandwidth Check) ---
plt.figure(figsize=(10, 8))


# Magnitude subplot
ax_mag_T = plt.subplot(2, 1, 1)
ax_mag_T.semilogx(omega, 20 * np.log10(mag_T), 'g', linewidth=2, label=r'Closed-Loop $T(s)$')
ax_mag_T.axhline(-3, color='gray', linestyle='--', label='-3 dB (Bandwidth)')
ax_mag_T.axvline(0.4, color='r', linestyle=':', label=r'Bandwidth $\omega_b \approx 0.4$ rad/s')
ax_mag_T.set_ylabel('Magnitude (dB)')
ax_mag_T.set_title(r'Closed-Loop Bode Plot $T(s)$ (Input to $\Theta_3$)')
ax_mag_T.legend()
ax_mag_T.grid(True, which="both", ls="-")


# Phase subplot
ax_phase_T = plt.subplot(2, 1, 2, sharex=ax_mag_T)
phase_deg_T = np.rad2deg(phase_T)
ax_phase_T.semilogx(omega, phase_deg_T, 'g', linewidth=2)
ax_phase_T.axhline(-180, color='gray', linestyle='--')
ax_phase_T.set_ylabel('Phase (degrees)')
ax_phase_T.set_xlabel('Frequency (rad/s)')
ax_phase_T.set_yticks([-270, -225, -180, -135, -90, -45, 0, 45])
ax_phase_T.grid(True, which="both", ls="-")
plt.tight_layout()


# Show all plots at once
plt.show()

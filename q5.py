import numpy as np
import matplotlib.pyplot as plt
import control as ct
from scipy.interpolate import interp1d

# --- System Parameters ---
J1, J2, J3 = 0.0025, 0.0018, 0.0018
b1, b2, b3 = 0.0023, 0.0002, 0.0001
k1, k2 = 2.7, 2.6
C = 0.1

# --- 1. Full Order Model Construction: G(s) (Input to Theta3 Position) ---
A = np.zeros((6, 6))
A[0, 1] = 1; A[2, 3] = 1; A[4, 5] = 1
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
B = np.zeros((6, 1))
B[1] = C / J1
C_pos = np.array([[0, 0, 0, 0, 1, 0]])
G_s = ct.ss(A, B, C_pos, np.array([[0]]))

# --- 2. P-Lead Controllers ---
# Controller D1 (alpha=0.2, wc=1.3 rad/s)
# Form: D(s) = K * (T*s + 1) / (alpha*T*s + 1)
K1, T1, alpha1 = 0.048428, 1.720052, 0.2
D1_s = ct.tf([K1 * T1, K1], [alpha1 * T1, 1])

# Controller D2 (alpha=0.35, wc=0.625 rad/s)
K2, T2, alpha2 = 0.017, 2.7, 0.35
D2_s = ct.tf([K2 * T2, K2], [alpha2 * T2, 1])

# --- 3. Open-Loop and Closed-Loop Systems ---
# Case 1
L1_s = D1_s * G_s
T1_s = ct.feedback(L1_s, 1)
# Case 2
L2_s = D2_s * G_s
T2_s = ct.feedback(L2_s, 1)

# --- 4. Plotting Setup ---
omega = np.logspace(-1, 2, 500) # Freq range from 0.1 rad/s to 100 rad/s

# Calculate Bode data
mag_L1, phase_L1, _ = ct.bode_plot(L1_s, omega, plot=False)
mag_T1, phase_T1, _ = ct.bode_plot(T1_s, omega, plot=False)
mag_L2, phase_L2, _ = ct.bode_plot(L2_s, omega, plot=False)
mag_T2, phase_T2, _ = ct.bode_plot(T2_s, omega, plot=False)

# --- 5. Bandwidth Calculation (BW: frequency where |T(jω)| = -3 dB) ---
def calculate_bandwidth(omega, mag_T):
    """Interpolates to find the frequency corresponding to -3 dB magnitude."""
    mag_db = 20 * np.log10(mag_T)
    # Check for DC gain. If not 0dB (i.e., not 1.0), adjust -3dB target
    if np.abs(mag_db[0]) > 0.1: # If DC gain is not near 0 dB
        target_db = mag_db[0] - 3.0
    else:
        target_db = -3.0

    # Ensure the magnitude curve is monotonic (or at least crosses -3dB once)
    try:
        # Interpolate between log(omega) and mag_db to find the target_db crossing
        bw_func = interp1d(mag_db[np.argmax(mag_db):], np.log10(omega[np.argmax(mag_db):]))
        log_bw = bw_func(target_db)
        return 10**log_bw
    except ValueError:
        # Fallback for complex curves (usually near resonance)
        idx = np.argmin(np.abs(mag_db - target_db))
        return omega[idx]

BW1 = calculate_bandwidth(omega, mag_T1)
BW2 = calculate_bandwidth(omega, mag_T2)

print(f"Controller D1 (alpha=0.2, wc=1.3 rad/s) Bandwidth (BW1): {BW1:.3f} rad/s")
print(f"Controller D2 (alpha=0.35, wc=0.625 rad/s) Bandwidth (BW2): {BW2:.3f} rad/s")

# --- 6. Plotting ---

# Plot 1: Open-Loop L(s) Bode Plots (Magnitude)
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
ax[0].semilogx(omega, 20 * np.log10(mag_L1), 'b', linewidth=2, label=r'$L_1(s)$ ($\alpha=0.2$)', alpha=0.7)
ax[0].semilogx(omega, 20 * np.log10(mag_L2), 'r', linewidth=2, label=r'$L_2(s)$ ($\alpha=0.35$)', alpha=0.7)
ax[0].axhline(0, color='gray', linestyle='--')
ax[0].axvline(1.3, color='b', linestyle=':', label=r'$\omega_{c1} = 1.3 \text{ rad/s}$')
ax[0].axvline(0.625, color='r', linestyle=':', label=r'$\omega_{c2} = 0.625 \text{ rad/s}$')
ax[0].set_ylabel('Magnitude (dB)')
ax[0].set_title('Open-Loop Bode Plots $L_i(s)$')
ax[0].legend(loc='lower left')
ax[0].grid(True, which="both", ls="-")

# Plot 1: Open-Loop L(s) Bode Plots (Phase)
ax[1].semilogx(omega, np.rad2deg(phase_L1), 'b', linewidth=2, label=r'$L_1(s)$ ($\alpha=0.2$)', alpha=0.7)
ax[1].semilogx(omega, np.rad2deg(phase_L2), 'r', linewidth=2, label=r'$L_2(s)$ ($\alpha=0.35$)', alpha=0.7)
ax[1].axhline(-120, color='gray', linestyle='--', label=r'Target Phase ($-120^\circ$)')
ax[1].axvline(1.3, color='b', linestyle=':')
ax[1].axvline(0.625, color='r', linestyle=':')
ax[1].set_xlabel('Frequency (rad/s)')
ax[1].set_ylabel('Phase (degrees)')
ax[1].set_yticks([-270, -225, -180, -135, -90])
ax[1].legend(loc='lower left')
ax[1].grid(True, which="both", ls="-")
plt.tight_layout()
plt.show()

# Plot 2: Closed-Loop T(s) Bode Plots (Magnitude and Phase)
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 8))

# Magnitude subplot
ax[0].semilogx(omega, 20 * np.log10(mag_T1), 'b', linewidth=2, label=r'$T_1(s)$ ($\omega_c=1.3$)', alpha=0.7)
ax[0].semilogx(omega, 20 * np.log10(mag_T2), 'r', linewidth=2, label=r'$T_2(s)$ ($\omega_c=0.625$)', alpha=0.7)
ax[0].axhline(-3, color='gray', linestyle='--', label='-3 dB (Bandwidth Definition)')
ax[0].axvline(BW1, color='b', linestyle=':', label=rf'$BW_1 \approx {BW1:.2f}$ rad/s')
ax[0].axvline(BW2, color='r', linestyle=':', label=rf'$BW_2 \approx {BW2:.2f}$ rad/s')
ax[0].set_ylabel('Magnitude (dB)')
ax[0].set_title(r'Closed-Loop Bode Plots $T_i(s)$ (Input to $\Theta_3$)')
ax[0].legend(loc='lower left')
ax[0].grid(True, which="both", ls="-")

# Phase subplot
ax[1].semilogx(omega, np.rad2deg(phase_T1), 'b', linewidth=2, label=r'$T_1(s)$ ($\omega_c=1.3$)', alpha=0.7)
ax[1].semilogx(omega, np.rad2deg(phase_T2), 'r', linewidth=2, label=r'$T_2(s)$ ($\omega_c=0.625$)', alpha=0.7)
ax[1].set_xlabel('Frequency (rad/s)')
ax[1].set_ylabel('Phase (degrees)')
ax[1].set_yticks([-180, -135, -90, -45, 0])
ax[1].legend(loc='lower left')
ax[1].grid(True, which="both", ls="-")
plt.tight_layout()
plt.show()

##################
# nothing from this file was put into the report 

# just needed it to generate the bode plots so i could see what the wc should be for the lead controllers
##################

import numpy as np
import matplotlib.pyplot as plt
import control as ct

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

# --- 2. Phase Lookup Targets (from Q5 Design) ---
# Case 1 (alpha=0.2): phi_required = -161.81 deg --> wc1 = 1.3 rad/s
# Case 2 (alpha=0.35): phi_required = -145.71 deg --> wc2 = 0.7 rad/s

phi_required_1 = -161.81
phi_required_2 = -145.71
wc1_design = 1.3
wc2_design = 0.625

# --- 3. Bode Plot Generation ---
omega = np.logspace(-1, 2, 500) # Freq range from 0.1 rad/s to 100 rad/s
mag, phase, omega_out = ct.bode_plot(G_s, omega, plot=False)
phase_deg = np.rad2deg(phase)

# --- 4. Plotting ---
plt.figure(figsize=(10, 5))
plt.semilogx(omega_out, phase_deg, 'k-', linewidth=2, label=r'Plant Phase $\angle G(j\omega)$')

# Horizontal lines for required phase
plt.axhline(phi_required_1, color='b', linestyle='--', label=r'$\phi_{req, 1} = -161.81^\circ$ ($\alpha=0.2$)')
plt.axhline(phi_required_2, color='r', linestyle='--', label=r'$\phi_{req, 2} = -145.71^\circ$ ($\alpha=0.35$)')

# Vertical lines for calculated crossover frequencies
plt.axvline(wc1_design, color='b', linestyle=':', label=r'$\omega_{c1} = 1.3 \text{ rad/s}$')
plt.axvline(wc2_design, color='r', linestyle=':', label=r'$\omega_{c2} = 0.625 \text{ rad/s}$')

# Add markers at the intersection points for visual verification
# We manually find the closest point in the data for the required frequency
idx1 = np.argmin(np.abs(phase_deg - phi_required_1))
idx2 = np.argmin(np.abs(phase_deg - phi_required_2))

plt.plot(omega_out[idx1], phase_deg[idx1], 'bo', markersize=8)
plt.plot(omega_out[idx2], phase_deg[idx2], 'ro', markersize=8)

plt.xlabel('Frequency (rad/s)')
plt.ylabel('Phase (degrees)')
plt.title(r'Verification of Crossover Frequency $\omega_c$ using Plant Phase $\angle G(j\omega)$')
plt.legend()
plt.grid(True, which="both", ls="-")
plt.yticks([-270, -225, -180, -161.81, -145.71, -135, -90])
plt.tight_layout()
plt.show()
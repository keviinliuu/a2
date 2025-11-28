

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


# --- 2. Closed-Loop System T(s) ---
# L(s) = Kp * G(s)
L_s = Kp * G_s


# T(s) = L(s) / (1 + L(s))
T_s = ct.feedback(L_s, 1)


# --- 3. Simulation: Step Response ---
# Simulate for 10 seconds, using 1 radian step input
t_time = np.linspace(0, 50, 1000)
t, y_cl = ct.step_response(T_s, T=t_time)


# --- 4. Plotting Results ---
plt.figure(figsize=(10, 6))
plt.plot(t, y_cl, 'b-', linewidth=2, label=r'Closed-Loop $\Theta_3$ Position')
plt.axhline(1.0, color='r', linestyle='--', label='Reference (1 Radian)')


plt.title(r'Closed-Loop Step Response (P-Controller, $K_p \approx 0.007384$)')
plt.xlabel('Time (seconds)')
plt.ylabel('Angular Position (radians)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# --- 5. Verification ---
# Expected Steady-State Error for Type 1 system with Kp controller
ess_calc = 1 / (1 + Kp * (C/0)) # Should be 0, but check actual final value
final_value = y_cl[-1]
print(f"Final Position (Steady State): {final_value:.6f} rad")
print(f"Steady State Error (1 - final_value): {1 - final_value:.6f} rad")

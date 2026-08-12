import numpy as np
import sympy as smp
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from matplotlib.animation import FuncAnimation, PillowWriter

# Define symbols
t, g, m1, m2, L1, L2 = smp.symbols('t g m1 m2 L1 L2')
theta1, theta2 = smp.symbols('theta1 theta2', cls=smp.Function)

# Define theta as functions of time
theta1 = theta1(t)
theta2 = theta2(t)
theta1_d = smp.diff(theta1, t)
theta2_d = smp.diff(theta2, t)
theta1_dd = smp.diff(theta1_d, t)
theta2_dd = smp.diff(theta2_d, t)

# Position coordinates
x1 = L1 * smp.sin(theta1)
y1 = -L1 * smp.cos(theta1)
x2 = x1 + L2 * smp.sin(theta2)
y2 = y1 - L2 * smp.cos(theta2)

# Kinetic Energy
T1 = 0.5 * m1 * (smp.diff(x1, t)**2 + smp.diff(y1, t)**2)
T2 = 0.5 * m2 * (smp.diff(x2, t)**2 + smp.diff(y2, t)**2)
T = T1 + T2

# Potential Energy
U1 = m1 * g * y1
U2 = m2 * g * y2
U = U1 + U2

# Lagrangian
L = T - U

# Equations of Motion
LE1 = smp.diff(L, theta1) - smp.diff(smp.diff(L, theta1_d), t)
LE2 = smp.diff(L, theta2) - smp.diff(smp.diff(L, theta2_d), t)

# Solve Lagrangian equations
sols = smp.solve([LE1, LE2], (theta1_dd, theta2_dd), simplify=False, rational=False)

# Lambdify solutions for numerical integration
dz1dt = smp.lambdify((t, g, m1, m2, L1, L2, theta1, theta2, theta1_d, theta2_d), sols[theta1_dd])
dz2dt = smp.lambdify((t, g, m1, m2, L1, L2, theta1, theta2, theta1_d, theta2_d), sols[theta2_dd])
dtheta1dt = smp.lambdify(theta1_d, theta1_d)
dtheta2dt = smp.lambdify(theta2_d, theta2_d)

# Define ODEs
def dSdt(S, t, g, m1, m2, L1, L2):
    theta1, z1, theta2, z2 = S
    return [dtheta1dt(z1), dz1dt(t, g, m1, m2, L1, L2, theta1, theta2, z1, z2), dtheta2dt(z2), dz2dt(t, g, m1, m2, L1, L2, theta1, theta2, z1, z2)]

# Set parameters and initial conditions
t = np.linspace(0, 15, 376)
g_val = 9.81
m1_val = float(input("Enter mass m1: "))
m2_val = float(input("Enter mass m2: "))
L1_val = float(input("Enter length L1: "))
L2_val = float(input("Enter length L2: "))
initial_theta1 = float(input("Enter initial angle for theta1 (in radians): "))
initial_theta1_d = float(input("Enter initial angular velocity for theta1: "))
initial_theta2 = float(input("Enter initial angle for theta2 (in radians): "))
initial_theta2_d = float(input("Enter initial angular velocity for theta2: "))
initial_conditions = [initial_theta1, initial_theta1_d, initial_theta2, initial_theta2_d]

# Solve ODE
ans = odeint(dSdt, y0=initial_conditions, t=t, args=(g_val, m1_val, m2_val, L1_val, L2_val))

theta1_vals = ans.T[0]
theta2_vals = ans.T[2]

# Get coordinates for animation
def get_coords(t, theta1, theta2, L1, L2):
    return (L1 * np.sin(theta1), -L1 * np.cos(theta1), L1 * np.sin(theta1) + L2 * np.sin(theta2), -L1 * np.cos(theta1) - L2 * np.cos(theta2))

x1, y1, x2, y2 = get_coords(t, theta1_vals, theta2_vals, L1_val, L2_val)

# Setup animation
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_facecolor('white')
ax.get_xaxis().set_ticks([])
ax.get_yaxis().set_ticks([])
ln1, = ax.plot([], [], 'ko-', lw=3, markersize=8)
trace1, = ax.plot([], [], 'r-', lw=1)
trace2, = ax.plot([], [], 'b-', lw=1)
ax.set_xlim(-(L1_val+L2_val+1), L1_val+L2_val+1)
ax.set_ylim(-(L1_val+L2_val+1), L1_val+L2_val+1)

def animate(i):
    ln1.set_data([0, x1[i], x2[i]], [0, y1[i], y2[i]])
    trace1.set_data(x1[:i+1], y1[:i+1])
    trace2.set_data(x2[:i+1], y2[:i+1])
    return ln1, trace1, trace2

ani = FuncAnimation(fig, animate, frames=len(t), interval=50, blit=True)
ani.save('double_pendulum.gif', writer=PillowWriter(fps=25))
plt.show()
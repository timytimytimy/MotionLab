"""Independent Python implementation of the E2 feedback law, MuJoCo 4.2.0."""
import json
import sys
import numpy as np
import mujoco as mj


def simulate(job):
    g = job["seed"]
    m = mj.MjModel.from_xml_string(job["xml"])
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    dt = m.opt.timestep
    mass = m.body_mass.sum()
    com = d.subtree_com[1, 2]
    y = d.xipos[:, 1]
    upper = np.dot(m.body_mass[2:5], y[2:5] - g['hip'][1]) / mass
    gradient = [upper]
    for j, key in [(5, 'H'), (6, 'K'), (8, 'A')]:
        h = g[key][1]
        gradient.append(np.dot(m.body_mass[j:9], y[j:9] - h) / mass - .5 * (d.subtree_com[1, 1] - h))
    gradient = np.array(gradient + gradient[1:])
    initial = d.qfrc_bias[6:].copy()
    initial[1:] += (com - d.xanchor[2:, 2]) * mass * 9.81 / 2
    c = g['control']
    cur, feedback = 0., np.zeros(7)
    stiffness = np.array([550, 770, 680, 720, 770, 680, 720])
    kp = np.array([850, 550, 450, 500, 550, 450, 500])
    kd = np.array([100, 70, 55, 60, 70, 55, 60])
    compliance = (np.pi * .2 * .3303)**2 / 1.6e6 + (np.pi * .01)**2 * (1/90000 + 1/120000)
    rows = []
    for i in range(-round(2.5/dt), round(job["duration"]/dt)+1):
        q, v = d.qpos[7:], d.qvel[6:]
        target = g['loss'] if round(.1/dt) <= i < round(.35/dt) else 0
        gas = c['neutral']['pressure'] * (1-2.5*cur) + .04251*np.pi*.01*q[0]/compliance/1000
        change = (c['back']-2.5*c['ab'])*cur + (c['neutral']['pressure']-gas)*c['pressureArm']
        d.qfrc_applied[6:] = initial - stiffness*q + feedback
        d.qfrc_applied[6] += change
        if i >= 0 and i % round(.02/dt) == 0:
            mj.mj_forward(m, d)
            # Accumulate the world force from every collision, independent of cfrc_ext.
            ground = np.zeros(3)
            wrench = np.zeros(6)
            for n in range(d.ncon):
                mj.mj_contactForce(m, d, n, wrench)
                ground += d.contact[n].frame.reshape(3, 3).T @ wrench[:3]
            rows.append([i*dt, *d.xpos[4], np.arctan2(d.xmat[2, 7], d.xmat[2, 4]),
                         q[0], *d.xpos[5:7].flat, *d.xpos[8], *ground, gas, *feedback[:4]])
        command = -kp*q - kd*v - gradient*(5000*(gradient@q)+1250*(gradient@v))
        if not job["active"] and i >= round(.1/dt):
            command[1:] = feedback[1:]
        cur += dt*(target-cur)/.045
        feedback += dt*(command-feedback)/.06
        mj.mj_step(m, d)
    return rows


assert mj.__version__ == '4.2.0'
json.dump([simulate(job) for job in json.load(sys.stdin)], sys.stdout, allow_nan=False)

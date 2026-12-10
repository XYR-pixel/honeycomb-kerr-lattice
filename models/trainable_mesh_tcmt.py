"""Zero-start S20–S23 TCMT for the 13-ring trainable mesh.

Time is in ps. The state b = a/sqrt(tau_rt) and port waves have units sqrt(W).
The two directions at each ring are interleaved (+, -), as in the transfer model.
"""
from dataclasses import dataclass
from time import time

from runtime import limit_native_threads

limit_native_threads()
import numpy as np
from scipy.linalg import expm, solve
from scipy.optimize import root

import honeycomb_paper_model as paper
from trainable_mesh_physics import EDGE_PINS, N, SIZE, THETA_NOMINAL


MODE = np.arange(SIZE) // 6 * 2 + np.arange(SIZE) % 2
OPPOSITE_PORT = np.arange(SIZE) ^ 1
OUTPUT = int(paper.OUTPUTS[1])
MODES = 2 * N
PORT_SUM = np.eye(MODES, dtype=complex)[MODE].T
TAU_LOWER_PS = paper.N_G_MZI * paper.L4_MZI / paper.C0 * 1e12
TAU_UPPER_PS = paper.N_G_MZI * (paper.L4_MZI + paper.DL_MZI) / paper.C0 * 1e12
PARTNERS = np.zeros((SIZE, 2), dtype=int)
for left, right in EDGE_PINS:
    PARTNERS[left] = right
    PARTNERS[right] = left


@dataclass(frozen=True)
class Protocol:
    # Power knots 0, 1/4, 1/2, 3/4, 1. The field interpolates linearly
    # between their square roots, then remains fixed at the final knot.
    ramp_ps: float = 1600.0
    step_ps: float = 8.0
    minimum_hold_ps: float = 1200.0
    maximum_hold_ps: float = 11200.0
    window_ps: float = 400.0
    relative_tolerance: float = 2e-4
    output_tolerance: float = 3e-6


@dataclass
class Terminal:
    state: np.ndarray
    output: np.ndarray
    converged: np.ndarray
    state_drift_relative: np.ndarray
    output_drift: np.ndarray
    scaled_residual: np.ndarray
    hold_ps: np.ndarray
    trace: np.ndarray
    all_port_drift: float | None = None


def field_ramp(fraction, start, finish):
    knots = start + (finish - start) * np.arange(5) / 4
    return np.interp(fraction, np.linspace(0, 1, 5), np.sqrt(knots))


class TCMT:
    """Analytically close instantaneous S23 feedback, preserving its carrier phase."""

    def __init__(self, condition, theta=THETA_NOMINAL, mask=None, *, spm=1.0, xpm=2.0,
                 resonance_shift_ghz=0.0):
        self.condition = condition
        self.theta = np.asarray(theta)
        self.mask = mask
        self.tau = condition.ng * paper.LR / paper.C0 * 1e12
        self.kappa = condition.kappa
        self.gamma = (3 * self.kappa**2 + condition.alpha0 * paper.LR) / (2 * self.tau)
        self.kerr = 2*np.pi * condition.frequency * condition.n2_m2_per_W / (
            condition.ng * condition.aeff_m2 * 1e12)
        self.tpa = paper.C0 * condition.beta_tpa_m_per_W / (
            2 * condition.ng * condition.aeff_m2 * 1e12)
        self.spm = spm
        self.xpm = xpm
        shifts = np.broadcast_to(resonance_shift_ghz, (N,))
        detuning = 2 * np.pi * (condition.detuning_ghz - np.repeat(shifts, 2)) * 1e-3
        self.diagonal = -self.gamma - 1j * detuning
        self.drive_factor = -1j * self.kappa / self.tau
        # E_out = J E_in + R b, J maps each incoming bus to its through port.
        self.radiation = -1j * self.kappa * PORT_SUM[:, OPPOSITE_PORT].T
        voltage = paper.V_PI * np.sqrt(np.mod(self.theta, 2*np.pi) / np.pi)
        self.feedback_upper, self.feedback_lower = paper.coupling_map_split(
            condition.frequency, voltage, edge_mask=mask,
        )
        feedback = self.feedback_upper + self.feedback_lower
        # J operates within each AMZI port pair. Close the four-port algebra
        # on each edge; external boundary drives have no direct AMZI path.
        incoming_b = np.zeros((SIZE, MODES), dtype=complex)
        fb_radiation = feedback @ self.radiation
        self.edge_closures = []
        for left, right in EDGE_PINS:
            ports = np.r_[left, right]
            through = ports ^ 1
            block = np.eye(4) - feedback[np.ix_(ports, through)]
            incoming_b[ports] = solve(block, fb_radiation[ports], check_finite=False)
            derivative = -1j * self.feedback_upper[np.ix_(ports, ports)]
            self.edge_closures.append((ports, solve(block, derivative, check_finite=False)))
        self.a = np.diag(self.diagonal) + self.drive_factor * PORT_SUM @ incoming_b
        self.drives = (self.drive_factor * PORT_SUM[:, paper.INPUTS]).T
        self.out_matrix = (incoming_b[OPPOSITE_PORT] + self.radiation).T
        self.out_direct = np.eye(SIZE)[paper.INPUTS ^ 1]
        self.eigenvalues = np.linalg.eigvals(self.a)
        self.steps = {}

    @property
    def linewidth_ghz(self):
        return self.gamma * 1000 / np.pi

    def nonlinear_rate(self, power):
        opposite = power[..., np.arange(MODES) ^ 1]
        return (-1j*self.kerr) * (self.spm*power + self.xpm*opposite) - self.tpa*(power + 2*opposite)

    def nonlinear(self, state):
        power = state.real**2 + state.imag**2
        return self.nonlinear_rate(power) * state

    def field(self, state, source):
        return state @ self.out_matrix + source @ self.out_direct

    def stationary(self, source, initial=None):
        """An algebraic search proxy. Its roots never stand in for time marching."""
        drive = source @ self.drives
        if initial is None or self.condition.linear:
            initial = solve(self.a, -drive, check_finite=False)
        if self.condition.linear:
            return initial

        def rhs(x):
            b = x[:MODES] + 1j*x[MODES:]
            r = self.a @ b + self.nonlinear(b) + drive
            return np.r_[r.real, r.imag]

        def jac(x):
            return self.jacobian(x[:MODES] + 1j*x[MODES:])

        guess = np.r_[initial.real, initial.imag]
        result = root(rhs, guess, jac=jac, options={"xtol": 1e-9, "maxfev": 120})
        residual = np.max(abs(rhs(result.x)))
        if not np.isfinite(residual) or residual > 1e-9:
            return None
        return result.x[:MODES] + 1j*result.x[MODES:]

    def jacobian(self, state):
        power = state.real**2 + state.imag**2
        base = self.a + np.diag(self.nonlinear_rate(power))
        mix = np.diag(state*(-1j*self.kerr*self.spm - self.tpa))
        cross = -1j*self.kerr*self.xpm - 2*self.tpa
        mix[np.arange(MODES), np.arange(MODES) ^ 1] = state*cross
        dx = base + 2*mix*state.real
        dy = 1j*base + 2*mix*state.imag
        return np.concatenate((np.column_stack((dx.real, dy.real)),
                               np.column_stack((dx.imag, dy.imag))), axis=0)

    def phase_gradient(self, state, source):
        row = self.out_matrix[:, OUTPUT]
        derivative = np.r_[row.real, -row.imag]
        adjoint = solve(self.jacobian(state).T, derivative, check_finite=False)
        outgoing = self.field(state, source)
        gradient = []
        for ports, closure in self.edge_closures:
            drive = self.drive_factor * (PORT_SUM[:, ports] @ (closure @ outgoing[ports]))
            gradient.append(-(adjoint[:MODES] @ drive.real + adjoint[MODES:] @ drive.imag))
        return np.asarray(gradient)

    def coefficients(self, step):
        """Exponential midpoint ETD2, with piecewise affine external field."""
        if step not in self.steps:
            identity = np.eye(MODES)
            half = expm(self.a * (0.5 * step))
            full = half @ half
            # A is nonsingular with positive intrinsic loss.
            q = solve(self.a, half - identity, check_finite=False)
            p = solve(self.a, full - identity, check_finite=False)
            # Integral of normalized linear slope forcing over the half/full step.
            q_slope = self.drives @ solve(self.a, q - 0.5*step*identity, check_finite=False).T / (0.5*step)
            p_slope = self.drives @ solve(self.a, p - step*identity, check_finite=False).T / step
            self.steps[step] = half.T, full.T, q.T, p.T, q_slope, p_slope
        return self.steps[step]

    def march(self, sources, protocol=Protocol(), *, start=0.0, finish=1.0, initial=None,
              record=False):
        """Advance one or multiple independent preparations, with per-sample checks."""
        sources = np.atleast_2d(np.asarray(sources, dtype=complex))
        state = np.zeros((len(sources), MODES), dtype=complex) if initial is None else np.atleast_2d(initial).copy()
        p = protocol
        h = p.step_ps
        ramp_steps = round(p.ramp_ps / h)
        window_steps = round(p.window_ps / h)
        if window_steps < 8 or not np.isclose(window_steps * h, p.window_ps):
            raise ValueError("The window must contain at least eight whole steps")
        half, full, q, phi, q_slope, p_slope = self.coefficients(h)
        drive = sources @ self.drives
        half_drive, full_drive = drive @ q, drive @ phi
        half_slope, full_slope = sources @ q_slope, sources @ p_slope
        target = np.sqrt(finish)
        line = (self.out_matrix[:, OUTPUT], self.out_direct[:, OUTPUT])
        final_source = sources * target
        direct = final_source @ line[1]
        converged = np.zeros(len(sources), dtype=bool)
        hold = np.zeros(len(sources))
        state_drift = output_drift = residual = None
        trace = []

        for index in range(ramp_steps):
            t = index / ramp_steps
            f0, fmid, f1 = field_ramp(t + np.arange(3)/(2*ramp_steps), start, finish)
            mid = state @ half + self.nonlinear(state) @ q + f0*half_drive + (fmid-f0)*half_slope
            state = state @ full + self.nonlinear(mid) @ phi + f0*full_drive + (f1-f0)*full_slope
            if record and (index + 1) % max(1, window_steps // 8) == 0:
                self.append_trace(trace, (index+1)*h, f1, state, sources, line)

        hold_limit = round(p.maximum_hold_ps / p.window_ps)
        for window in range(hold_limit):
            # Once a sample passes a full window, keep that terminal and elapsed time.
            active = ~converged
            piece, half_f, full_f, read_direct = state[active], (
                target*half_drive[active]), target*full_drive[active], direct[active]
            reference = piece.copy()
            reference_output = piece @ line[0] + read_direct
            span_state = np.zeros(len(piece))
            span_output = np.zeros(len(piece))
            for index in range(window_steps):
                mid = piece @ half + self.nonlinear(piece) @ q + half_f
                piece = piece @ full + self.nonlinear(mid) @ phi + full_f
                if (index + 1) % max(1, window_steps // 8) == 0 or index == window_steps - 1:
                    span_state = np.maximum(span_state, np.max(abs(piece-reference), axis=1))
                    span_output = np.maximum(span_output, abs(piece @ line[0] + read_direct - reference_output))
                    if record:
                        self.append_trace(trace, p.ramp_ps + (window*window_steps+index+1)*h,
                                          target, piece, sources[active], line)
            state[active] = piece
            if state_drift is None:
                state_drift = np.zeros(len(sources))
                output_drift = np.zeros(len(sources))
                residual = np.zeros(len(sources))
            # For a zero-drive decay, use the work-point source/state scale rather
            # than divide by a disappearing state.
            scale = np.maximum(np.max(abs(piece), axis=1), .1*np.linalg.norm(sources[active], axis=1))
            scale = np.maximum(scale, 1e-12)
            state_drift[active] = span_state / scale
            output_drift[active] = span_output
            rhs = piece @ self.a.T + self.nonlinear(piece) + target*drive[active]
            residual[active] = np.max(abs(rhs), axis=1) / (2*self.gamma*scale)
            hold[active] = (window+1)*window_steps*h
            converged |= ((hold >= p.minimum_hold_ps) & (state_drift <= p.relative_tolerance)
                          & (output_drift <= p.output_tolerance) & (residual <= p.relative_tolerance))
            if np.all(converged):
                break
        return Terminal(state, state @ line[0] + direct, converged, state_drift, output_drift,
                        residual, hold, np.asarray(trace))

    @staticmethod
    def append_trace(trace, time, field_scale, state, sources, line):
        output = state[0] @ line[0] + field_scale * (sources[0] @ line[1])
        trace.append((time, field_scale**2, output.real, output.imag,
                      np.sum(abs(state[0])**2), np.max(abs(state[0])**2)))

    def with_delays(self, source, protocol=Protocol(step_ps=.2), *, finish=1.0, deadline=None):
        """RK4 method of steps with physical split-arm delays and linear history."""
        source = np.asarray(source, dtype=complex)
        p, h = protocol, protocol.step_ps
        delays = np.array([TAU_UPPER_PS, TAU_LOWER_PS]) / h
        if min(delays) < 1:
            raise ValueError("Delay integration needs step <= shortest arm delay")
        indices = np.arange(SIZE)[:, None]
        upper = self.feedback_upper[indices, PARTNERS]
        lower = self.feedback_lower[indices, PARTNERS]
        ring = np.zeros(MODES, dtype=complex)
        history = np.zeros((int(np.ceil(max(delays)))+4, SIZE), dtype=complex)
        ramp_steps = round(p.ramp_ps / h)
        hold_steps = round(p.maximum_hold_ps / h)
        window_steps = round(p.window_ps / h)
        sample_steps = max(window_steps // 8, 1)
        external = np.zeros(SIZE, dtype=complex)
        external[paper.INPUTS] = source
        out = np.zeros(SIZE, dtype=complex)
        trace = []
        coarse_times = np.arange(ramp_steps*2+1)/(2*ramp_steps)
        ramp_fields = field_ramp(coarse_times, 0.0, finish)

        def delayed(target):
            indices = np.floor(target).astype(int)
            weights = (target - indices)[:, None]
            return (1-weights)*history[indices % len(history)] + weights*history[(indices+1) % len(history)]

        def coupling(time, scale):
            hist_u, hist_l = delayed(time - delays)
            return (np.sum(upper*hist_u[PARTNERS] + lower*hist_l[PARTNERS], axis=1)
                    + scale*external)

        def rhs(state, incoming):
            drive = incoming.reshape(N, 3, 2).sum(axis=1).ravel()
            return self.diagonal*state + self.nonlinear(state) + self.drive_factor*drive

        target = np.sqrt(finish)
        state_span, output_span = 0.0, 0.0
        passed = False
        for i in range(ramp_steps + hold_steps + 1):
            if deadline is not None and i % 1024 == 0 and time() >= deadline:
                raise TimeoutError("Reached the delayed-model integration deadline")
            f0, fmid, f1 = ramp_fields[2*i:2*i+3] if i < ramp_steps else (target,)*3
            incoming = coupling(i, f0)
            out = incoming[OPPOSITE_PORT] - 1j*self.kappa*ring[MODE[OPPOSITE_PORT]]
            history[i % len(history)] = out
            if i == ramp_steps:
                ref_ring, ref_out = ring.copy(), out[OUTPUT]
                ref_ports = out.copy()
                port_span = 0.0
            if i >= ramp_steps and ((i-ramp_steps) % sample_steps == 0):
                state_span = max(state_span, np.max(abs(ring-ref_ring)))
                output_span = max(output_span, abs(out[OUTPUT]-ref_out))
                port_span = max(port_span, np.max(abs(out-ref_ports)))
            if i % sample_steps == 0:
                trace.append((i*h, f0**2, out[OUTPUT].real, out[OUTPUT].imag,
                              np.sum(abs(ring)**2), np.max(abs(ring)**2)))
            if i > ramp_steps and (i-ramp_steps) % window_steps == 0:
                scale = max(np.max(abs(ring)), .1*np.linalg.norm(source), 1e-12)
                relative = state_span/scale
                residual = np.max(abs(rhs(ring, incoming))) / (2*self.gamma*scale)
                passed = ((i-ramp_steps)*h >= p.minimum_hold_ps and relative <= p.relative_tolerance
                          and port_span <= p.output_tolerance and residual <= p.relative_tolerance)
                if passed or i == ramp_steps + hold_steps:
                    break
                ref_ring, ref_out, ref_ports = ring.copy(), out[OUTPUT], out.copy()
                state_span, output_span, port_span = 0.0, 0.0, 0.0
            if i == ramp_steps + hold_steps:
                raise ValueError("Delayed maximum hold must be a multiple of the window")
            incoming_half = coupling(i+.5, fmid)
            incoming_end = coupling(i+1, f1)
            k1 = rhs(ring, incoming)
            k2 = rhs(ring + .5*h*k1, incoming_half)
            k3 = rhs(ring + .5*h*k2, incoming_half)
            k4 = rhs(ring + h*k3, incoming_end)
            ring += h/6 * (k1 + 2*(k2+k3) + k4)
        return Terminal(ring[None], out[[OUTPUT]], np.array([passed]), np.array([relative]),
                        np.array([output_span]), np.array([residual]),
                        np.array([(i-ramp_steps)*h]), np.asarray(trace), float(port_span))

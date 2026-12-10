"""Steady-state field solver and sensitivities for trainable-mesh experiments."""
from dataclasses import dataclass, replace

from runtime import limit_native_threads

limit_native_threads()
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import root

import honeycomb_paper_model as paper


N = paper.N_NODES
N_PHASES = len(paper.EDGES)
SIZE = paper.NPORT
EYE = np.eye(SIZE, dtype=complex)
RINGS = np.arange(SIZE).reshape(N, 6)
BLOCK_ROWS = RINGS[:, :, None]
BLOCK_COLS = RINGS[:, None, :]
ROWS = np.arange(SIZE)
# A plus input produces odd outgoing ports, and a minus input produces even ones.
OUT_STATE_COLUMN = 2 * (ROWS // 6) + (ROWS + 1) % 2
EDGE_PINS = tuple(
    (paper.pins(a, f"MZI_{i:02d}"), paper.pins(b, f"MZI_{i:02d}"))
    for i, (a, b) in enumerate(paper.EDGES, 1)
)
THETA_NOMINAL = np.pi * (paper.BIAS_V / paper.V_PI) ** 2
RESIDUAL_LIMIT = 1e-8


@dataclass(frozen=True)
class Condition:
    platform: str
    n2_m2_per_W: float
    beta_tpa_m_per_W: float
    ng: float
    aeff_m2: float
    kappa: float
    loss_db_cm: float
    detuning_ghz: float
    power_mw: float

    @property
    def frequency(self):
        return paper.F0 + self.detuning_ghz * 1e9

    @property
    def alpha0(self):
        return self.loss_db_cm * (100 * np.log(10) / 10)

    @property
    def linear(self):
        return self.n2_m2_per_W == 0 and self.beta_tpa_m_per_W == 0

    def as_linear(self):
        return replace(self, n2_m2_per_W=0.0, beta_tpa_m_per_W=0.0)

    def linewidth(self):
        tau = self.ng * paper.LR / paper.C0
        intrinsic_log_power_loss = self.alpha0 * paper.LR
        external_log_power_loss = -3 * np.log1p(-self.kappa**2)
        rho = np.exp(-0.5 * (intrinsic_log_power_loss + external_log_power_loss))
        phase_fwhm = 4 * np.arcsin((1 - rho) / (2 * np.sqrt(rho)))
        return {
            "phase_FWHM_rad": float(phase_fwhm),
            "cold_loaded_Q_FWHM": float(2 * np.pi * paper.F0 * tau / phase_fwhm),
            "cold_intrinsic_Q_decay": float(2 * np.pi * paper.F0 * tau / intrinsic_log_power_loss),
            "cold_external_Q_3bus_decay": float(2 * np.pi * paper.F0 * tau / external_log_power_loss),
        }


SOI = Condition("SOI", paper.N2_SI, paper.BETA_TPA_SI, paper.NG, paper.AEFF, .10, 2.0, -3.5, 79.0)
ALGAAS = Condition("AlGaAsOI", 2.6e-17, 0.0, 3.70, 1.1e-13, .10, .4, -3.5, 9.48)


@dataclass
class State:
    power: np.ndarray
    next_power: np.ndarray
    incoming: np.ndarray
    outgoing: np.ndarray
    arcs: np.ndarray
    blocks: np.ndarray
    drives: np.ndarray
    phase: np.ndarray
    scattering: np.ndarray
    lu: tuple
    residual: float = np.nan
    method: str = ""


class ConvergenceError(RuntimeError):
    pass


def ring_response(condition, power, kerr_factors=None):
    """Call the paper's S18/S19 blocks with powers in W, I=P/Aeff."""
    blocks, d_plus, d_minus, phi_plus, phi_minus, *_ = paper.ring_block_and_drives(
        condition.frequency, power[:, 0] / condition.aeff_m2, power[:, 1] / condition.aeff_m2,
        n2=condition.n2_m2_per_W, beta_tpa=condition.beta_tpa_m_per_W,
        alpha0=condition.alpha0, kappa=condition.kappa, ng=condition.ng, kerr_factors=kerr_factors,
    )
    return blocks, np.stack((d_plus, d_minus), axis=1), np.column_stack((phi_plus, phi_minus))


def by_direction(fields):
    return fields.reshape(-1, 3, 2).transpose(0, 2, 1)


class Mesh:
    """Full bidirectional network, with an optional frozen-intensity ring intervention."""

    def __init__(self, condition, theta=THETA_NOMINAL, edge_mask=None, *, kerr_factors=None):
        self.condition = condition
        self.kerr_factors = (1., 2.) if kerr_factors is None else kerr_factors
        if condition.beta_tpa_m_per_W and self.kerr_factors != (1., 2.):
            raise ValueError("Independent Kerr factors require zero TPA in this solver")
        self.theta = np.asarray(theta)
        self.mask = np.ones(N_PHASES) if edge_mask is None else np.asarray(edge_mask)
        # theta is a phase, while the existing AMZI entry point takes unsigned voltage.
        voltage = paper.V_PI * np.sqrt(np.mod(self.theta, 2 * np.pi) / np.pi)
        self.upper, lower = paper.coupling_map_split(condition.frequency, voltage, edge_mask=self.mask)
        self.feedback = self.upper + lower
        self.partners = np.zeros((SIZE, 2), dtype=int)
        for left, right in EDGE_PINS:
            self.partners[left] = right
            self.partners[right] = left
        self.weight = self.feedback[ROWS[:, None], self.partners]
        self.linear_state = self.evaluate(np.zeros((N, 2)), np.zeros(SIZE, dtype=complex)) if condition.linear else None

    @staticmethod
    def external(source):
        external = np.zeros(SIZE, dtype=complex)
        external[paper.INPUTS] = source
        return external

    def evaluate(self, power, external):
        blocks, drives, phase = ring_response(self.condition, power, self.kerr_factors)
        scattering = np.zeros((SIZE, SIZE), dtype=complex)
        scattering[BLOCK_ROWS, BLOCK_COLS] = blocks
        product = self.weight[:, 0, None] * scattering[self.partners[:, 0]]
        product += self.weight[:, 1, None] * scattering[self.partners[:, 1]]
        lu = lu_factor(EYE - product, check_finite=False)
        return self.fields(power, external, blocks, drives, phase, scattering, lu)

    @staticmethod
    def fields(power, external, blocks, drives, phase, scattering, lu):
        incoming = lu_solve(lu, external, check_finite=False)
        outgoing = np.einsum("rij,rj->ri", blocks, incoming.reshape(N, 6)).ravel()
        arcs = np.einsum("rdij,rdj->rdi", drives, by_direction(incoming))
        next_power = np.mean(abs(arcs)**2, axis=-1)
        return State(power, next_power, incoming, outgoing, arcs, blocks, drives, phase, scattering, lu)

    def derivatives(self, state, *, theta=False):
        """Differentiate the field linear system, then the circulation map.

        Differentiate S and D with respect to effective P via a central stencil.
        Each color/direction is independent in that effective-power representation.
        Apply the exact cross-Kerr/TPA mixing matrix after the field derivative.
        """
        n_p = N * 2
        if self.condition.linear:
            n_p = 0
        n_t = N_PHASES if theta else 0
        count = n_p + n_t
        direct_out = np.zeros((SIZE, count), dtype=complex)
        direct_arc = np.zeros((N, 2, 3, count), dtype=complex)
        if n_p:
            step = 1e-6  # W of effective power
            perturbation = step / sum(self.kerr_factors)
            s_hi, d_hi, _ = ring_response(self.condition, state.power + perturbation, self.kerr_factors)
            s_lo, d_lo, _ = ring_response(self.condition, state.power - perturbation, self.kerr_factors)
            inc = state.incoming.reshape(N, 6)
            direct_out[ROWS, OUT_STATE_COLUMN] = np.einsum(
                "rij,rj->ri", (s_hi - s_lo) / (2 * step), inc,
            ).ravel()
            d_arc = np.einsum(
                "rdij,rdj->rdi", (d_hi - d_lo) / (2 * step), by_direction(state.incoming),
            ).reshape(n_p, 3)
            direct_arc.reshape(n_p, 3, count)[np.arange(n_p), :, np.arange(n_p)] = d_arc
        rhs = self.feedback @ direct_out
        if theta:
            for edge, (left, right) in enumerate(EDGE_PINS):
                matrix = -1j * self.upper[np.ix_(right, left)]
                rhs[right, n_p + edge] = matrix @ state.outgoing[left]
                rhs[left, n_p + edge] = matrix.T @ state.outgoing[right]
        incoming_prime = lu_solve(state.lu, rhs, check_finite=False)
        outgoing_prime = state.scattering @ incoming_prime + direct_out
        arc_prime = np.einsum(
            "rdij,rdjk->rdik", state.drives,
            incoming_prime.reshape(N, 3, 2, count).transpose(0, 2, 1, 3),
        ) + direct_arc
        power_prime = (2 * np.mean((state.arcs.conj()[..., None] * arc_prime).real, axis=2)).reshape(2 * N, count)
        if n_p:
            for arr in (power_prime, outgoing_prime):
                pcols = arr[:, :n_p].reshape(len(arr), N, 2)
                spm, xpm = self.kerr_factors
                pcols[:] = spm*pcols + xpm*pcols[:, :, ::-1]
        return power_prime, outgoing_prime

    def solve(self, source, initial=None, *, clamp=None, max_nfev=75, fallback=True):
        external = self.external(source)
        if self.condition.linear:
            ref = self.linear_state
            state = self.fields(
                ref.power, external, ref.blocks, ref.drives, ref.phase, ref.scattering, ref.lu,
            )
            state.power = state.next_power.copy()
            if clamp is not None:
                state.power[clamp[0]] = clamp[1]
            state.residual, state.method = 0.0, "linear"
            return state
        free = np.ones((N, 2), dtype=bool)
        full = np.zeros((N, 2)) if initial is None else initial.copy()
        if clamp is not None:
            free[clamp[0]] = False
            full[clamp[0]] = clamp[1]

        cache_x, cache_state = None, None

        def eval_free(x):
            nonlocal cache_x, cache_state
            if cache_x is None or not np.array_equal(cache_x, x):
                full[free] = x
                cache_state = self.evaluate(full.copy(), external)
                cache_x = x.copy()
            return cache_state

        def residual(x):
            state = eval_free(x)
            return (state.next_power - state.power)[free]

        def jacobian(x):
            mapped, _ = self.derivatives(eval_free(x))
            active = free.ravel()
            return mapped[np.ix_(active, active)] - np.eye(np.count_nonzero(active))

        def assess(x, method):
            state = eval_free(x)
            state.residual = np.max(abs(residual(x))) / max(np.max(state.next_power), 1e-12)
            state.method = method
            if np.min(state.power) >= -1e-10 and state.residual <= RESIDUAL_LIMIT:
                return state
            return None

        x0 = full[free].copy()
        # A few damped iterations offer a better cold guess and accept very close warm starts.
        for _ in range(3 if initial is None else 1):
            state = assess(x0, "initial_or_picard")
            if state is not None:
                return state
            x0 += 0.45 * residual(x0)

        solution = root(residual, x0, jac=jacobian, method="hybr",
                        options={"maxfev": max_nfev, "xtol": 1e-10, "factor": 0.5})
        result = assess(solution.x, "hybr")
        if result is not None:
            return result
        if fallback:
            positive_init = np.maximum(eval_free(solution.x).next_power[free], 1e-12)
            scale = max(np.max(positive_init), 1e-9)
            fit = root(lambda u: residual(scale * u**2) / scale,
                       np.sqrt(positive_init / scale),
                       jac=lambda u: jacobian(scale * u**2) * (2 * u)[None, :], method="lm",
                       options={"maxiter": max_nfev, "ftol": 1e-11, "xtol": 1e-11})
            result = assess(scale * fit.x**2, "lm_positive")
            if result is not None:
                return result
        raise ConvergenceError(f"relative residual {cache_state.residual:.3e}")

    def readout_gradient(self, state):
        """Implicit derivative of unit-gain Re(E_Out2) with respect to the 15 phases."""
        power, outgoing = self.derivatives(state, theta=True)
        row = outgoing[paper.OUTPUTS[1]].real
        if self.condition.linear:
            return row
        cols = 2 * N
        d_power = np.linalg.solve(np.eye(cols) - power[:, :cols], power[:, cols:])
        return row[cols:] + row[:cols] @ d_power

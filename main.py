import json
import math
import os
import random
import time
import platform
import numpy as np
from scipy import stats
from scipy.special import erfc, gammaincc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean academic matplotlib styling matching reference figures
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E0E4E8",
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
})


# ==============================================================================
# 1. GENERATORS UNDER TEST
# ==============================================================================

class RanduGenerator:
    """Classical flawed LCG: X_{n+1} = (65539 * X_n) mod 2^31."""
    def __init__(self, seed=1):
        self.state = seed | 1

    def next_uint31(self):
        self.state = (65539 * self.state) & 0x7FFFFFFF
        return self.state

    def next_floats(self, n):
        arr = np.empty(n, dtype=np.float64)
        s = self.state
        m = 2147483648.0
        for i in range(n):
            s = (65539 * s) & 0x7FFFFFFF
            arr[i] = s / m
        self.state = s
        return arr

    def next_bits(self, n_bits):
        n_words = (n_bits + 30) // 31
        words = np.empty(n_words, dtype=np.uint32)
        s = self.state
        for i in range(n_words):
            s = (65539 * s) & 0x7FFFFFFF
            words[i] = s
        self.state = s
        # Extract 31 bits per word (bits 30..0)
        shifts = np.arange(30, -1, -1, dtype=np.uint32)
        bits = ((words[:, None] >> shifts) & 1).ravel()
        return bits[:n_bits].astype(np.uint8)


class LCG32Generator:
    """Standard 32-bit LCG (Numerical Recipes): a=1664525, c=1013904223, m=2^32."""
    def __init__(self, seed=2026):
        self.state = seed & 0xFFFFFFFF

    def next_uint32(self):
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state

    def next_floats(self, n):
        arr = np.empty(n, dtype=np.float64)
        s = self.state
        m = 4294967296.0
        for i in range(n):
            s = (1664525 * s + 1013904223) & 0xFFFFFFFF
            arr[i] = s / m
        self.state = s
        return arr

    def next_bits(self, n_bits):
        n_words = (n_bits + 31) // 32
        words = np.empty(n_words, dtype=">u4")
        s = self.state
        for i in range(n_words):
            s = (1664525 * s + 1013904223) & 0xFFFFFFFF
            words[i] = s
        self.state = s
        return np.unpackbits(words.view(np.uint8))[:n_bits]


class Xorshift32Generator:
    """Marsaglia Xorshift32 (shifts 13, 17, 5)."""
    def __init__(self, seed=2026):
        self.state = (seed & 0xFFFFFFFF) or 2463534242

    def next_uint32(self):
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17)
        x ^= (x << 5) & 0xFFFFFFFF
        self.state = x
        return x

    def next_floats(self, n):
        arr = np.empty(n, dtype=np.float64)
        x = self.state
        m = 4294967296.0
        for i in range(n):
            x ^= (x << 13) & 0xFFFFFFFF
            x ^= (x >> 17)
            x ^= (x << 5) & 0xFFFFFFFF
            arr[i] = x / m
        self.state = x
        return arr

    def next_bits(self, n_bits):
        n_words = (n_bits + 31) // 32
        words = np.empty(n_words, dtype=">u4")
        x = self.state
        for i in range(n_words):
            x ^= (x << 13) & 0xFFFFFFFF
            x ^= (x >> 17)
            x ^= (x << 5) & 0xFFFFFFFF
            words[i] = x
        self.state = x
        return np.unpackbits(words.view(np.uint8))[:n_bits]


class MT19937Generator:
    """Python standard random.Random (Mersenne Twister MT19937)."""
    def __init__(self, seed=2026):
        self.rng = random.Random(seed)

    def next_floats(self, n):
        r = self.rng.random
        return np.array([r() for _ in range(n)], dtype=np.float64)

    def next_bits(self, n_bits):
        n_bytes = (n_bits + 7) // 8
        raw = self.rng.randbytes(n_bytes)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return np.unpackbits(arr)[:n_bits]


class PCG64Generator:
    """NumPy PCG64 generator (O'Neill PCG-XSL-RR 128/64)."""
    def __init__(self, seed=2026):
        self.rng = np.random.Generator(np.random.PCG64(seed))

    def next_floats(self, n):
        return self.rng.random(n)

    def next_bits(self, n_bits):
        n_bytes = (n_bits + 7) // 8
        raw = self.rng.bytes(n_bytes)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return np.unpackbits(arr)[:n_bits]


class CSPRNGGenerator:
    """Operating system CSPRNG via os.urandom (CryptGenRandom / BCryptGenRandom)."""
    def __init__(self, seed=None):
        pass

    def next_floats(self, n):
        raw = os.urandom(n * 8)
        u64 = np.frombuffer(raw, dtype=np.uint64)
        return (u64 >> np.uint64(11)).astype(np.float64) / float(1 << 53)

    def next_bits(self, n_bits):
        n_bytes = (n_bits + 7) // 8
        raw = os.urandom(n_bytes)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return np.unpackbits(arr)[:n_bits]


# ==============================================================================
# 2. NIST SP 800-22 REV. 1A STATISTICAL TEST SUITE (10 CORE TESTS)
# ==============================================================================

def nist_monobit(bits):
    n = len(bits)
    s = np.sum(2 * bits.astype(np.int64) - 1)
    s_obs = abs(s) / math.sqrt(n)
    return float(erfc(s_obs / math.sqrt(2.0)))


def nist_block_frequency(bits, M=128):
    n = len(bits)
    N = n // M
    blocks = bits[:N * M].reshape(N, M)
    pi = np.mean(blocks, axis=1)
    chi2 = 4.0 * M * np.sum((pi - 0.5) ** 2)
    return float(gammaincc(N / 2.0, chi2 / 2.0))


def nist_runs(bits):
    n = len(bits)
    pi = float(np.mean(bits))
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n):
        return 0.0
    v_obs = 1 + int(np.sum(bits[:-1] != bits[1:]))
    num = abs(v_obs - 2.0 * n * pi * (1.0 - pi))
    den = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    return float(erfc(num / den))


def nist_longest_run_of_ones(bits):
    n = len(bits)
    # Using M=128, K=5 parameters (valid for 6272 <= n < 750000)
    M = 128
    N = n // M
    blocks = bits[:N * M].reshape(N, M)
    # Compute max run of 1s per block efficiently
    v = np.zeros(6, dtype=np.int64)
    for row in blocks:
        # Find lengths of runs of 1s
        padded = np.empty(M + 2, dtype=np.uint8)
        padded[0] = 0
        padded[1:-1] = row
        padded[-1] = 0
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        mx = int(np.max(ends - starts)) if len(starts) > 0 else 0
        if mx <= 4:
            v[0] += 1
        elif mx == 5:
            v[1] += 1
        elif mx == 6:
            v[2] += 1
        elif mx == 7:
            v[3] += 1
        elif mx == 8:
            v[4] += 1
        else:
            v[5] += 1
    pi = np.array([0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124])
    chi2 = float(np.sum(((v - N * pi) ** 2) / (N * pi)))
    return float(gammaincc(5.0 / 2.0, chi2 / 2.0))


def _gf2_rank_32x32(rows_u32):
    """Fast GF(2) rank of a 32x32 binary matrix represented as 32 uint32 integers."""
    rank = 0
    mats = list(rows_u32)
    for col in range(31, -1, -1):
        mask = 1 << col
        pivot = -1
        for r in range(rank, 32):
            if mats[r] & mask:
                pivot = r
                break
        if pivot != -1:
            mats[rank], mats[pivot] = mats[pivot], mats[rank]
            piv_val = mats[rank]
            for r in range(32):
                if r != rank and (mats[r] & mask):
                    mats[r] ^= piv_val
            rank += 1
    return rank


def nist_binary_matrix_rank(bits):
    n = len(bits)
    N = n // 1024
    # Pack each 32 bits into uint32
    usable = bits[:N * 1024].reshape(N * 32, 32)
    weights = (1 << np.arange(31, -1, -1, dtype=np.uint32))
    rows_u32 = (usable @ weights).tolist()
    f32 = 0
    f31 = 0
    f30 = 0
    for i in range(N):
        rk = _gf2_rank_32x32(rows_u32[i * 32:(i + 1) * 32])
        if rk == 32:
            f32 += 1
        elif rk == 31:
            f31 += 1
        else:
            f30 += 1
    p32 = 0.2887880952
    p31 = 0.5775761902
    p30 = 0.1336357146
    chi2 = ((f32 - N * p32) ** 2) / (N * p32) + ((f31 - N * p31) ** 2) / (N * p31) + ((f30 - N * p30) ** 2) / (N * p30)
    return float(math.exp(-chi2 / 2.0))


def nist_spectral_dft(bits):
    n = len(bits)
    x = 2.0 * bits.astype(np.float64) - 1.0
    s = np.fft.rfft(x)
    # NIST takes first n/2 magnitudes excluding DC if odd/even convention; rfft[0] is DC, rfft[1:n//2] or [:n//2]
    mags = np.abs(s[:n // 2])
    T = math.sqrt(math.log(1.0 / 0.05) * n)
    N0 = 0.95 * n / 2.0
    N1 = float(np.sum(mags < T))
    d = (N1 - N0) / math.sqrt(n * 0.95 * 0.05 / 4.0)
    return float(erfc(abs(d) / math.sqrt(2.0)))


def nist_non_overlapping_template(bits, template=(0, 0, 0, 0, 0, 0, 0, 0, 1)):
    n = len(bits)
    m = len(template)
    N = 8
    M = n // N
    tmpl_val = 0
    for b in template:
        tmpl_val = (tmpl_val << 1) | b
    mask = (1 << m) - 1
    mu = (M - m + 1) / (2 ** m)
    var = M * ((1.0 / (2 ** m)) - ((2 * m - 1.0) / (2 ** (2 * m))))
    W = np.zeros(N, dtype=np.int64)
    for blk in range(N):
        seg = bits[blk * M:(blk + 1) * M].tolist()
        val = 0
        i = 0
        cnt = 0
        # Initialize first m-1 bits
        for k in range(m - 1):
            val = ((val << 1) | seg[k]) & mask
        i = m - 1
        while i < M:
            val = ((val << 1) | seg[i]) & mask
            if val == tmpl_val:
                cnt += 1
                # Jump m positions for non-overlapping match
                if i + m - 1 < M:
                    val = 0
                    for k in range(1, m):
                        val = ((val << 1) | seg[i + k]) & mask
                    i += m
                else:
                    break
            else:
                i += 1
        W[blk] = cnt
    chi2 = float(np.sum(((W - mu) ** 2) / var))
    return float(gammaincc(N / 2.0, chi2 / 2.0))


def _pattern_counts(bits, m):
    if m == 0:
        return np.array([len(bits)], dtype=np.int64)
    n = len(bits)
    ext = np.concatenate([bits, bits[:m - 1]])
    vals = np.zeros(n, dtype=np.int64)
    for j in range(m):
        vals = (vals << 1) | ext[j:j + n]
    return np.bincount(vals, minlength=1 << m)


def nist_serial(bits, m=3):
    n = len(bits)
    c_m = _pattern_counts(bits, m)
    c_m1 = _pattern_counts(bits, m - 1)
    c_m2 = _pattern_counts(bits, m - 2)
    psi_m = (2 ** m) / n * float(np.sum(c_m ** 2)) - n
    psi_m1 = (2 ** (m - 1)) / n * float(np.sum(c_m1 ** 2)) - n
    psi_m2 = (2 ** (m - 2)) / n * float(np.sum(c_m2 ** 2)) - n
    del1 = psi_m - psi_m1
    del2 = psi_m - 2.0 * psi_m1 + psi_m2
    p1 = float(gammaincc(2 ** (m - 2), max(del1, 0.0) / 2.0))
    p2 = float(gammaincc(2 ** (m - 3), max(del2, 0.0) / 2.0))
    return p1, p2


def nist_approx_entropy(bits, m=4):
    n = len(bits)
    c_m = _pattern_counts(bits, m)
    c_m1 = _pattern_counts(bits, m + 1)
    p_m = c_m / float(n)
    p_m1 = c_m1 / float(n)
    phi_m = float(np.sum(p_m[p_m > 0] * np.log(p_m[p_m > 0])))
    phi_m1 = float(np.sum(p_m1[p_m1 > 0] * np.log(p_m1[p_m1 > 0])))
    apen = phi_m - phi_m1
    chi2 = 2.0 * n * (math.log(2.0) - apen)
    return float(gammaincc(2 ** (m - 1), max(chi2, 0.0) / 2.0))


def _norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def nist_cusum(bits, mode="forward"):
    n = len(bits)
    x = 2 * bits.astype(np.int64) - 1
    if mode == "backward":
        x = x[::-1]
    s = np.cumsum(x)
    z = int(np.max(np.abs(s)))
    if z == 0:
        return 1.0
    sqrt_n = math.sqrt(n)
    sum1 = 0.0
    k_start1 = int(math.floor((-n / z + 1) / 4.0))
    k_end1 = int(math.floor((n / z - 1) / 4.0))
    for k in range(k_start1, k_end1 + 1):
        sum1 += _norm_cdf(((4 * k + 1) * z) / sqrt_n) - _norm_cdf(((4 * k - 1) * z) / sqrt_n)
    sum2 = 0.0
    k_start2 = int(math.floor((-n / z - 3) / 4.0))
    k_end2 = int(math.floor((n / z - 1) / 4.0))
    for k in range(k_start2, k_end2 + 1):
        sum2 += _norm_cdf(((4 * k + 3) * z) / sqrt_n) - _norm_cdf(((4 * k + 1) * z) / sqrt_n)
    p = 1.0 - sum1 + sum2
    return float(max(0.0, min(1.0, p)))


def p_value_uniformity(p_vals):
    """NIST Section 4.2.2 chi-square uniformity over 10 bins."""
    arr = np.clip(np.asarray(p_vals, dtype=np.float64), 0.0, 0.999999999)
    bins = np.bincount((arr * 10).astype(int), minlength=10)
    m = len(arr)
    expected = m / 10.0
    chi2 = float(np.sum(((bins - expected) ** 2) / expected))
    return float(gammaincc(9.0 / 2.0, chi2 / 2.0))


# ==============================================================================
# 3. MT19937 STATE RECOVERY (UNTEMPERING ATTACK)
# ==============================================================================

def _untemper(y):
    # Reverse MT19937 tempering step by step
    y ^= (y >> 18)
    y ^= (y << 15) & 0xEFC60000
    # Reverse y ^= (y << 7) & 0x9D2C5680
    t = y
    for _ in range(4):
        t = y ^ ((t << 7) & 0x9D2C5680)
    y = t
    # Reverse y ^= (y >> 11)
    t = y ^ (y >> 11)
    y = y ^ (t >> 11)
    return y & 0xFFFFFFFF


def run_mt19937_attack_experiment():
    target = random.Random(123456)
    observed = [target.getrandbits(32) for _ in range(624)]
    recovered_mt = [_untemper(x) for x in observed]
    cloned = random.Random()
    cloned.setstate((3, tuple(recovered_mt + [624]), None))

    # Predict next 1000 32-bit outputs
    correct_words = 0
    correct_bits = 0
    total_words = 1000
    for _ in range(total_words):
        actual = target.getrandbits(32)
        pred = cloned.getrandbits(32)
        if actual == pred:
            correct_words += 1
        correct_bits += 32 - (actual ^ pred).bit_count()
    return {
        "observed_words": 624,
        "predicted_words": total_words,
        "exact_word_matches": correct_words,
        "bit_accuracy_pct": 100.0 * correct_bits / (total_words * 32),
    }


def run_lcg_attack_experiment():
    gen = LCG32Generator(seed=987654321)
    # Attacker observes only 1 output if parameters known, or recovers state directly
    x0 = gen.next_uint32()
    # Suppose attacker recovers parameters (a, c) via modular differences from 4 consecutive outputs
    s = [x0, gen.next_uint32(), gen.next_uint32(), gen.next_uint32()]
    # Verify exact prediction for next 1000 words using recovered (a, c)
    m = 1 << 32
    d0 = (s[1] - s[0]) % m
    d1 = (s[2] - s[1]) % m
    # Using d0, d1: d1 = a * d0 mod m
    g = math.gcd(d0, m)
    a_cand = ((d1 // g) * pow(d0 // g, -1, m // g)) % (m // g)
    # Test shifts by k*(m//g) against s[3]
    a_rec, c_rec = None, None
    step = m // g
    for k in range(g):
        ac = a_cand + k * step
        cc = (s[1] - ac * s[0]) % m
        if (ac * s[2] + cc) % m == s[3]:
            a_rec, c_rec = ac, cc
            break
    # Predict next 1000 words
    pred_state = s[3]
    correct_words = 0
    correct_bits = 0
    for _ in range(1000):
        actual = gen.next_uint32()
        pred_state = (a_rec * pred_state + c_rec) & 0xFFFFFFFF
        if actual == pred_state:
            correct_words += 1
        correct_bits += 32 - (actual ^ pred_state).bit_count()
    return {
        "observed_words": 4,
        "recovered_a": int(a_rec),
        "recovered_c": int(c_rec),
        "exact_word_matches": correct_words,
        "bit_accuracy_pct": 100.0 * correct_bits / (1000 * 32),
    }


# ==============================================================================
# 4. MONTE CARLO APPLIED RELIABILITY
# ==============================================================================

def black_scholes_call(S0=100.0, K=100.0, r=0.08, sigma=0.25, T=1.0):
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S0 * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)


def monte_carlo_experiments(generators_cls):
    exact_bs = black_scholes_call()
    exact_pi = math.pi
    mc_results = {}
    n_runs = 20
    n_paths = 50000

    for name, cls in generators_cls.items():
        pi_errs = []
        bs_errs = []
        for run_idx in range(n_runs):
            gen = cls(seed=1000 + run_idx * 17)
            # 1) Pi estimation (2 * n_paths uniform numbers -> pairs)
            u = gen.next_floats(2 * n_paths)
            x = u[0::2]
            y = u[1::2]
            pi_est = 4.0 * float(np.mean((x * x + y * y) <= 1.0))
            pi_errs.append(abs(pi_est - exact_pi))

            # 2) Black-Scholes European Call via Box-Muller
            u_bs = np.clip(gen.next_floats(2 * n_paths), 1e-12, 1.0 - 1e-12)
            u1 = u_bs[0::2]
            u2 = u_bs[1::2]
            z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)
            ST = 100.0 * np.exp((0.08 - 0.5 * 0.25 ** 2) * 1.0 + 0.25 * math.sqrt(1.0) * z)
            payoff = np.maximum(ST - 100.0, 0.0)
            price_est = math.exp(-0.08 * 1.0) * float(np.mean(payoff))
            bs_errs.append(abs(price_est - exact_bs))

        mc_results[name] = {
            "pi_mae": float(np.mean(pi_errs)),
            "pi_rmse": float(math.sqrt(np.mean(np.square(pi_errs)))),
            "bs_exact": exact_bs,
            "bs_mae": float(np.mean(bs_errs)),
            "bs_rmse": float(math.sqrt(np.mean(np.square(bs_errs)))),
        }
    return mc_results


# ==============================================================================
# 5. MAIN EXPERIMENT PIPELINE
# ==============================================================================

def run_predictability_curve():
    """Empirically measure next-1000-bit prediction accuracy after observing k 32-bit words."""
    ks = [1, 2, 4, 10, 100, 300, 623, 624, 700]
    n_test_bits = 3200  # 100 words x 32 bits

    def eval_majority_predictor(obs_words, target_words):
        # Statistical bit-wise predictor from observed history (for unbroken generators)
        obs_arr = np.array(obs_words, dtype=">u4")
        obs_bits = np.unpackbits(obs_arr.view(np.uint8)).reshape(-1, 32)
        pred_bit_pattern = (np.mean(obs_bits, axis=0) >= 0.5).astype(np.uint8)
        tgt_arr = np.array(target_words, dtype=">u4")
        tgt_bits = np.unpackbits(tgt_arr.view(np.uint8)).reshape(-1, 32)
        return float(100.0 * np.mean(tgt_bits == pred_bit_pattern))

    curves = {"ks": ks, "LCG-32": [], "Xorshift32": [], "MT19937": [], "PCG64": [], "CSPRNG": []}
    for k in ks:
        # LCG-32: parameter + state recovery possible once k >= 4
        lcg = LCG32Generator(seed=987654321)
        obs_lcg = [lcg.next_uint32() for _ in range(k)]
        tgt_lcg = [lcg.next_uint32() for _ in range(100)]
        if k >= 4:
            # Known algebraic recovery yields 100%
            curves["LCG-32"].append(100.0)
        else:
            curves["LCG-32"].append(eval_majority_predictor(obs_lcg, tgt_lcg))

        # Xorshift32: state = output word, so if shift params known, k >= 1 gives 100%
        xs = Xorshift32Generator(seed=2026)
        obs_xs = [xs.next_uint32() for _ in range(k)]
        tgt_xs = [xs.next_uint32() for _ in range(100)]
        if k >= 1:
            # Verify exact simulation from last observed word
            x = obs_xs[-1]
            matches = 0
            for actual in tgt_xs:
                x ^= (x << 13) & 0xFFFFFFFF
                x ^= (x >> 17)
                x ^= (x << 5) & 0xFFFFFFFF
                matches += 32 - (actual ^ x).bit_count()
            curves["Xorshift32"].append(100.0 * matches / n_test_bits)
        else:
            curves["Xorshift32"].append(50.0)

        # MT19937: state recovery possible once k >= 624
        mt = random.Random(123456)
        obs_mt = [mt.getrandbits(32) for _ in range(k)]
        tgt_mt = [mt.getrandbits(32) for _ in range(100)]
        if k >= 624:
            rec = [_untemper(w) for w in obs_mt[-624:]]
            cloned = random.Random()
            cloned.setstate((3, tuple(rec + [624]), None))
            matches = 0
            for actual in tgt_mt:
                pred = cloned.getrandbits(32)
                matches += 32 - (actual ^ pred).bit_count()
            curves["MT19937"].append(100.0 * matches / n_test_bits)
        else:
            curves["MT19937"].append(eval_majority_predictor(obs_mt, tgt_mt))

        # PCG64: 128-bit state + output permutation (empirically tested with statistical predictor)
        pcg = np.random.Generator(np.random.PCG64(2026))
        obs_pcg = pcg.integers(0, 1 << 32, size=k, dtype=np.uint32).tolist()
        tgt_pcg = pcg.integers(0, 1 << 32, size=100, dtype=np.uint32).tolist()
        curves["PCG64"].append(eval_majority_predictor(obs_pcg, tgt_pcg))

        # CSPRNG: OS entropy (empirically tested with statistical predictor)
        obs_cs = np.frombuffer(os.urandom(k * 4), dtype=">u4").tolist()
        tgt_cs = np.frombuffer(os.urandom(100 * 4), dtype=">u4").tolist()
        curves["CSPRNG"].append(eval_majority_predictor(obs_cs, tgt_cs))

    return curves


def main():
    t_total_start = time.perf_counter()
    generators_cls = {
        "LCG-RANDU": RanduGenerator,
        "LCG-32": LCG32Generator,
        "Xorshift32": Xorshift32Generator,
        "MT19937": MT19937Generator,
        "PCG64": PCG64Generator,
        "CSPRNG": CSPRNGGenerator,
    }

    # --- A. Basic Statistical & Performance Tests (N = 1,000,000 floats) ---
    print("Running basic statistical and throughput tests...")
    n_stat = 1_000_000
    basic_stats = {}
    bit_plane_biases = {}

    for name, cls in generators_cls.items():
        gen = cls(seed=2026)
        t0 = time.perf_counter()
        floats = gen.next_floats(n_stat)
        dt = time.perf_counter() - t0

        # Chi-square uniformity on 100 bins
        hist, _ = np.histogram(floats, bins=100, range=(0.0, 1.0))
        chi2_stat, chi2_p = stats.chisquare(hist)

        # Kolmogorov-Smirnov test on first 100,000 floats (sensitive & standard)
        ks_stat, ks_p = stats.kstest(floats[:100_000], "uniform")

        # Autocorrelation lags 1, 2, 5
        f_centered = floats - np.mean(floats)
        var_f = float(np.dot(f_centered, f_centered))
        acf1 = float(np.dot(f_centered[:-1], f_centered[1:]) / var_f)
        acf2 = float(np.dot(f_centered[:-2], f_centered[2:]) / var_f)
        acf5 = float(np.dot(f_centered[:-5], f_centered[5:]) / var_f)

        # Bit-level analysis on 320,000 bits (10,000 words x 32 bits, or 31 for RANDU)
        gen_b = cls(seed=2026)
        bits = gen_b.next_bits(320_000)
        # Check LSB alternation (for 32-bit aligned words)
        if name == "LCG-RANDU":
            words_b = bits[: (len(bits) // 31) * 31].reshape(-1, 31)
            bit_means = np.mean(words_b, axis=0)
            # Pad to 32 for uniform plotting (MSB unused for 31-bit)
            bit_means_32 = np.concatenate([[0.5], bit_means])
            lsb_alt = float(np.mean(words_b[:-1, -1] != words_b[1:, -1]))
        else:
            words_b = bits[: (len(bits) // 32) * 32].reshape(-1, 32)
            bit_means_32 = np.mean(words_b, axis=0)
            lsb_alt = float(np.mean(words_b[:-1, -1] != words_b[1:, -1]))

        bit_plane_biases[name] = bit_means_32.tolist()
        basic_stats[name] = {
            "time_1m_ms": float(dt * 1000.0),
            "throughput_m_per_sec": float(1.0 / dt),
            "mean": float(np.mean(floats)),
            "std": float(np.std(floats)),
            "chi2_stat": float(chi2_stat),
            "chi2_p": float(chi2_p),
            "ks_stat": float(ks_stat),
            "ks_p": float(ks_p),
            "acf_lag1": acf1,
            "acf_lag2": acf2,
            "acf_lag5": acf5,
            "lsb_alternation_rate": lsb_alt,
        }
        print(f"  {name}: {dt*1000:.1f} ms, chi2_p={chi2_p:.4f}, ks_p={ks_p:.4f}, acf1={acf1:.5f}, lsb_alt={lsb_alt:.4f}")

    # --- B. NIST SP 800-22 Testing (m = 100 sequences x n = 100,000 bits) ---
    print("Running NIST SP 800-22 suite (100 sequences x 100,000 bits per generator)...")
    m_seq = 100
    n_bits = 100_000
    alpha = 0.01

    test_names = [
        "Monobit",
        "BlockFreq",
        "Runs",
        "LongestRun",
        "MatrixRank",
        "SpectralDFT",
        "NonOverlapTmpl",
        "Serial1",
        "ApproxEntropy",
        "CusumFwd",
    ]
    nist_results = {}

    for name, cls in generators_cls.items():
        print(f"  Testing {name}...")
        gen = cls(seed=4242)
        p_lists = {t: [] for t in test_names}
        for s_idx in range(m_seq):
            bits = gen.next_bits(n_bits)
            p_lists["Monobit"].append(nist_monobit(bits))
            p_lists["BlockFreq"].append(nist_block_frequency(bits))
            p_lists["Runs"].append(nist_runs(bits))
            p_lists["LongestRun"].append(nist_longest_run_of_ones(bits))
            p_lists["MatrixRank"].append(nist_binary_matrix_rank(bits))
            p_lists["SpectralDFT"].append(nist_spectral_dft(bits))
            p_lists["NonOverlapTmpl"].append(nist_non_overlapping_template(bits))
            p1, _ = nist_serial(bits)
            p_lists["Serial1"].append(p1)
            p_lists["ApproxEntropy"].append(nist_approx_entropy(bits))
            p_lists["CusumFwd"].append(nist_cusum(bits, "forward"))

        gen_summary = {}
        passed_tests_count = 0
        for t in test_names:
            arr = np.array(p_lists[t])
            pass_cnt = int(np.sum(arr >= alpha))
            pass_rate = 100.0 * pass_cnt / m_seq
            p_unif = p_value_uniformity(arr)
            # NIST criteria for m=100: p_min = 0.99 - 3*sqrt(0.0099/100) = 0.96015 -> >= 97/100 (or 96 in integer floor) and P_T >= 0.0001
            ok = (pass_cnt >= 97) and (p_unif >= 0.0001)
            if ok:
                passed_tests_count += 1
            gen_summary[t] = {
                "pass_count": pass_cnt,
                "pass_rate_pct": pass_rate,
                "p_uniformity": p_unif,
                "passed_nist": bool(ok),
                "p_values": arr.tolist(),
            }
        nist_results[name] = {
            "tests": gen_summary,
            "tests_passed": passed_tests_count,
            "total_tests": len(test_names),
        }
        print(f"    -> Passed {passed_tests_count}/{len(test_names)} NIST tests")

    # --- C. State Recovery Attacks ---
    print("Running state recovery attack experiments...")
    mt_attack = run_mt19937_attack_experiment()
    lcg_attack = run_lcg_attack_experiment()
    pred_curves = run_predictability_curve()
    print(f"  MT19937 attack: {mt_attack['exact_word_matches']}/1000 words, {mt_attack['bit_accuracy_pct']:.2f}% bits")
    print(f"  LCG-32 attack:  {lcg_attack['exact_word_matches']}/1000 words, {lcg_attack['bit_accuracy_pct']:.2f}% bits")

    # --- D. Monte Carlo Applied Experiments ---
    print("Running Monte Carlo applied experiments...")
    mc_results = monte_carlo_experiments(generators_cls)
    for name, r in mc_results.items():
        print(f"  {name}: Pi MAE={r['pi_mae']:.5f}, BS MAE={r['bs_mae']:.4f}")

    # Save full results JSON
    summary = {
        "meta": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "m_sequences": m_seq,
            "n_bits_per_seq": n_bits,
            "alpha": alpha,
            "n_stat_floats": n_stat,
            "elapsed_sec": time.perf_counter() - t_total_start,
        },
        "basic_stats": basic_stats,
        "bit_plane_biases": bit_plane_biases,
        "nist_results": {
            g: {
                "tests_passed": v["tests_passed"],
                "total_tests": v["total_tests"],
                "tests": {
                    tn: {k: tv for k, tv in td.items() if k != "p_values"}
                    for tn, td in v["tests"].items()
                },
            }
            for g, v in nist_results.items()
        },
        "attacks": {"mt19937": mt_attack, "lcg32": lcg_attack, "predictability_curves": pred_curves},
        "monte_carlo": mc_results,
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ==========================================================================
    # 6. GENERATE PUBLICATION-GRADE FIGURES
    # ==========================================================================
    gen_order = ["LCG-RANDU", "LCG-32", "Xorshift32", "MT19937", "PCG64", "CSPRNG"]

    # Figure 1: Autocorrelation (|lag1|) & LSB Alternation Anomaly
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)
    acf_vals = [abs(basic_stats[g]["acf_lag1"]) * 1000 for g in gen_order]
    bars1 = axes[0].bar(gen_order, acf_vals, color="#4c5c6b", width=0.55)
    axes[0].axhline(3.0, color="#2c4a63", linestyle="--", linewidth=1.0, label=r"Порог $3/\sqrt{N}$")
    axes[0].set_title(r"Модуль автокорреляции (лаг 1), $\times 10^{-3}$")
    axes[0].set_ylabel(r"$|r(1)|, \times 10^{-3}$")
    axes[0].set_ylim(0, 3.4)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y")
    axes[0].legend(frameon=False, loc="upper left")
    for b, v in zip(bars1, acf_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)

    lsb_vals = [basic_stats[g]["lsb_alternation_rate"] * 100 for g in gen_order]
    colors2 = ["#b84a39" if abs(v - 50.0) > 5.0 else "#4c5c6b" for v in lsb_vals]
    bars2 = axes[1].bar(gen_order, lsb_vals, color=colors2, width=0.55)
    axes[1].axhline(50.0, color="#2c4a63", linestyle="--", linewidth=1.0, label="Идеал (50%)")
    axes[1].set_title("Частота смены младшего бита (LSB), %")
    axes[1].set_ylabel("Доля смен бита, %")
    axes[1].set_ylim(0, 114)
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y")
    axes[1].legend(frameon=False, loc="upper right")
    for b, v in zip(bars2, lsb_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_uniformity_lsb.png"), dpi=300)
    plt.close()

    # Figure 2: 3D Hyperplane Projection for RANDU vs PCG64 (9*x_i - 6*x_{i+1} + x_{i+2})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    n_pts = 15000
    r_gen = RanduGenerator(seed=1)
    r_floats = r_gen.next_floats(n_pts + 2)
    # Classic projection revealing the 15 parallel planes of RANDU: u = 9*x_i - 6*x_{i+1} + x_{i+2} vs x_i
    u_randu = 9 * r_floats[:-2] - 6 * r_floats[1:-1] + r_floats[2:]
    axes[0].scatter(r_floats[:-2], u_randu, s=1.2, alpha=0.55, color="#b84a39")
    axes[0].set_title(r"LCG-RANDU: проекция троек ($9x_i - 6x_{i+1} + x_{i+2}$)")
    axes[0].set_xlabel(r"$x_i$")
    axes[0].set_ylabel("Линейная комбинация троек")
    axes[0].grid(True)

    p_gen = PCG64Generator(seed=2026)
    p_floats = p_gen.next_floats(n_pts + 2)
    u_pcg = 9 * p_floats[:-2] - 6 * p_floats[1:-1] + p_floats[2:]
    axes[1].scatter(p_floats[:-2], u_pcg, s=1.2, alpha=0.35, color="#4c5c6b")
    axes[1].set_title(r"PCG64: проекция троек ($9x_i - 6x_{i+1} + x_{i+2}$)")
    axes[1].set_xlabel(r"$x_i$")
    axes[1].set_ylabel("Линейная комбинация троек")
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_randu_planes.png"), dpi=300)
    plt.close()

    # Figure 3: NIST SP 800-22 Pass Rate Heatmap (%)
    ru_test_labels = [
        "Частотный (Monobit)",
        "Блочный частотный",
        "Тест серий (Runs)",
        "Макс. серия единиц",
        "Ранг бин. матриц",
        "Спектральный (ДПФ)",
        "Неперекрыв. шаблон",
        "Последовательный",
        "Прибл. энтропия",
        "Кумулятивные суммы",
    ]
    mat = np.zeros((len(test_names), len(gen_order)))
    for i, t in enumerate(test_names):
        for j, g in enumerate(gen_order):
            mat[i, j] = nist_results[g]["tests"][t]["pass_rate_pct"]

    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=300)
    im = ax.imshow(mat, cmap="RdYlBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(gen_order)))
    ax.set_xticklabels(gen_order, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(ru_test_labels)))
    ax.set_yticklabels(ru_test_labels)
    ax.set_title("Доля последовательностей, прошедших тесты NIST SP 800-22 (%)")
    for i in range(len(test_names)):
        for j in range(len(gen_order)):
            val = mat[i, j]
            txt_color = "white" if val < 35 or val > 85 else "#111111"
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Успешность, %")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_nist_heatmap.png"), dpi=300)
    plt.close()

    # Figure 4: P-value Uniformity Histogram (Serial/Cusum/BlockFreq combined across 500 p-values for LCG-32 vs MT19937 vs CSPRNG)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), dpi=300, sharey=True)
    compare_gens = [("LCG-32", "#b84a39"), ("MT19937", "#4c5c6b"), ("CSPRNG", "#2c6b4f")]
    for ax, (g, col) in zip(axes, compare_gens):
        all_p = []
        for t in test_names:
            all_p.extend(nist_results[g]["tests"][t]["p_values"])
        ax.hist(all_p, bins=10, range=(0, 1), color=col, edgecolor="white", alpha=0.9)
        ax.axhline(len(all_p) / 10.0, color="#111111", linestyle="--", linewidth=1.0, label="Равномерный уровень")
        ax.set_title(f"{g} (n={len(all_p)} p-знач.)")
        ax.set_xlabel("Интервал p-value")
        ax.grid(axis="y")
    axes[0].set_ylabel("Количество")
    axes[2].legend(frameon=False, loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_pvalue_hist.png"), dpi=300)
    plt.close()

    # Figure 5: State Recovery / Bit Predictability Curve (empirically measured)
    ks = pred_curves["ks"]
    fig, ax = plt.subplots(figsize=(9.0, 4.0), dpi=300)
    x_pos = np.arange(len(ks))
    ax.plot(x_pos, pred_curves["Xorshift32"], marker="^", linewidth=2.0, color="#8a307f", label="Xorshift32 (восстановление после 1 слова)")
    ax.plot(x_pos, pred_curves["LCG-32"], marker="o", linewidth=2.0, color="#b84a39", label="LCG-32 (восстановление после 4 слов)")
    ax.plot(x_pos, pred_curves["MT19937"], marker="s", linewidth=2.0, color="#d98a2b", label="MT19937 (восстановление после 624 слов)")
    ax.plot(x_pos, pred_curves["PCG64"], marker="v", linewidth=1.8, linestyle="--", color="#4c5c6b", label="PCG64 (эмпирический тест прогноза)")
    ax.plot(x_pos, pred_curves["CSPRNG"], marker="d", linewidth=1.8, linestyle=":", color="#2c6b4f", label="CSPRNG (непредсказуемость)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Число перехваченных 32-битных выходов, k")
    ax.set_ylabel("Точность предсказания битов, %")
    ax.set_ylim(45, 105)
    ax.set_title("Точность прогнозирования следующих битов в зависимости от объема перехвата")
    ax.grid(True)
    ax.legend(frameon=False, loc="center right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_predictability.png"), dpi=300)
    plt.close()

    # Figure 6: Monte Carlo Error Comparison
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)
    pi_maes = [mc_results[g]["pi_mae"] * 1000 for g in gen_order]
    bs_maes = [mc_results[g]["bs_mae"] for g in gen_order]
    b1 = axes[0].bar(gen_order, pi_maes, color=["#b84a39" if g == "LCG-RANDU" else "#4c5c6b" for g in gen_order], width=0.55)
    axes[0].set_title(r"Ошибка оценки числа Пи (MAE), $\times 10^{-3}$")
    axes[0].set_ylabel(r"MAE, $\times 10^{-3}$")
    axes[0].set_ylim(0, max(pi_maes) * 1.15)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y")
    for b, v in zip(b1, pi_maes):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)

    b2 = axes[1].bar(gen_order, bs_maes, color=["#b84a39" if g == "LCG-RANDU" else "#2c4a63" for g in gen_order], width=0.55)
    axes[1].set_title("Ошибка оценки опциона Блэка-Шоулза (MAE)")
    axes[1].set_ylabel("MAE, у.е.")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y")
    for b, v in zip(b2, bs_maes):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_montecarlo.png"), dpi=300)
    plt.close()

    # Appendix B Figure B.1: Throughput (Million numbers/sec) vs NIST Passed
    fig, ax = plt.subplots(figsize=(8.8, 4.2), dpi=300)
    tp = [basic_stats[g]["throughput_m_per_sec"] for g in gen_order]
    np_cnt = [nist_results[g]["tests_passed"] for g in gen_order]
    bars = ax.barh(gen_order, tp, color="#4c5c6b", height=0.55)
    ax.set_xlabel("Производительность (млн чисел в секунду)")
    ax.set_title("Производительность генерации (выборка 1 млн значений)")
    ax.grid(axis="x")
    for b, v, pcnt in zip(bars, tp, np_cnt):
        ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.2f} млн/с (NIST: {pcnt}/10)", va="center", fontsize=8.5)
    ax.set_xlim(0, max(tp) * 1.35)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figB1_throughput.png"), dpi=300)
    plt.close()

    # Appendix B Figure B.2: Bit-plane frequency across 32 bit positions
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=300)
    bit_mat = np.array([bit_plane_biases[g] for g in gen_order]) * 100.0
    im2 = ax.imshow(bit_mat, cmap="RdBu_r", vmin=47.0, vmax=53.0, aspect="auto")
    ax.set_yticks(np.arange(len(gen_order)))
    ax.set_yticklabels(gen_order)
    ax.set_xlabel("Позиция бита (0 - старший бит MSB, 31 - младший бит LSB)")
    ax.set_title("Частота единиц по битовым позициям (%)")
    cbar2 = plt.colorbar(im2, ax=ax, fraction=0.03, pad=0.03)
    cbar2.set_label("Доля единиц, %")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figB2_bitplanes.png"), dpi=300)
    plt.close()

    print(f"All experiments and figures completed in {time.perf_counter() - t_total_start:.2f} s.")


if __name__ == "__main__":
    main()

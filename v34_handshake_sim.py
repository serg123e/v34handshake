"""
V.34 Modem Handshake Simulator — Dual State Machine Architecture

Simulates a V.34 modem connection between a Calling modem and an Answering modem,
with a telephone line model introducing propagation delay. Each modem runs its own
state machine; audio is generated as a consequence of state transitions.

Supports initial handshake (Phases 1-4), data mode, and configurable retrains.

Based on ITU-T V.34, V.8, and V.21 specifications.
"""

import argparse
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Role(Enum):
    CALLER = "call"
    ANSWERER = "ans"


class ModemState(Enum):
    IDLE = auto()

    # Pre-connection
    DIALING = auto()
    RINGING = auto()
    WAIT_ANSWER = auto()

    # Phase 1 — V.8
    V8_ANSAM = auto()
    V8_CM = auto()
    V8_JM = auto()
    V8_CJ = auto()

    # Phase 2 — Ranging / Probing
    PH2_INFO0 = auto()
    PH2_TONE_AB = auto()
    PH2_L1 = auto()
    PH2_L2 = auto()
    PH2_TONE_AB_2 = auto()
    PH2_L1_2 = auto()
    PH2_L2_2 = auto()
    PH2_INFO1 = auto()

    # Phase 3 — Training (Figure 19 / V.34)
    PH3_S1 = auto()
    PH3_S1_BAR = auto()
    PH3_MD = auto()
    PH3_S2 = auto()
    PH3_S2_BAR = auto()
    PH3_PP = auto()
    PH3_TRN = auto()
    PH3_J = auto()
    PH3_J_PRIME = auto()
    PH3_WAIT_PEER_TRAIN = auto()

    # Phase 4 — Final bidirectional training
    PH4_TRN = auto()

    # Data mode
    DATA = auto()

    # Retrain
    RETRAIN_INIT = auto()

    DONE = auto()


class SignalType(Enum):
    """Labels for audio segments placed on the timeline."""
    SILENCE = "silence"
    DTMF = "dtmf"
    DIALTONE = "dialtone"
    RINGBACK = "ringback"
    ANSAM = "ansam"
    V21_CM = "v21_cm"
    V21_JM = "v21_jm"
    V21_CJ = "v21_cj"
    INFO0 = "info0"
    TONE_A = "tone_a"
    TONE_B = "tone_b"
    L1_PROBE = "l1"
    L2_PROBE = "l2"
    TONE_S = "tone_s"
    TONE_S_BAR = "tone_s_bar"
    TONE_MD = "tone_md"
    TONE_PP = "tone_pp"
    QAM_TRN = "qam_trn"
    QAM_J = "qam_j"
    QAM_J_PRIME = "qam_j_prime"
    QAM_DATA = "qam_data"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class HandshakeConfig:
    sample_rate: int = 44100

    # Line parameters
    line_delay_ms: float = 25.0
    line_attenuation_db: float = -3.0

    # Pre-connect
    dial_digits: str = "84959622403"
    dtmf_digit_dur: float = 0.15
    dtmf_pause_dur: float = 0.05
    dialtone_pre: float = 0.5
    num_rings: int = 1
    ring_on_s: float = 1.0
    ring_off_s: float = 4.0
    post_ring_silence_s: float = 0.5

    # V.8 timing
    ansam_duration_s: float = 3.3
    cm_repeats: int = 6
    jm_repeats: int = 4
    cj_repeats: int = 6

    # Phase 2 — INFO / probing
    l1_duration_s: float = 0.16
    l2_duration_s: float = 0.40
    tone_ab_dur1_s: float = 0.10
    tone_ab_dur2_s: float = 0.01

    # Phase 3 — Training (symbol periods, T = 1/3000 s)
    s_symbols: int = 128
    s_bar_symbols: int = 16
    md_symbols: int = 32
    pp_symbols: int = 48
    trn_symbols_ans: int = 5000
    trn_symbols_call: int = 7000
    j_repeats: int = 8
    j_prime_repeats: int = 3

    # Phase 4
    final_trn_symbols: int = 7500

    # Data
    data_duration_s: float = 2.0

    # Retrain
    num_retrains: int = 2
    retrain_type: str = "full"         # "full" = Phase 2+, "short" = Phase 3+
    retrain_trn_symbols: int = 3000
    time_before_retrain_s: float = 2.0

    # Volumes
    vol_dtmf: float = 0.50
    vol_dialtone: float = 0.35
    vol_ringback: float = 0.40
    vol_ansam: float = 0.50
    vol_v21: float = 0.30
    vol_info: float = 0.25
    vol_tone: float = 0.30
    vol_probing: float = 0.30
    vol_qam: float = 0.30


# ---------------------------------------------------------------------------
# Signal — a named audio chunk placed on the timeline
# ---------------------------------------------------------------------------

@dataclass
class Signal:
    signal_type: SignalType
    start_time: float        # seconds from t=0
    audio: np.ndarray        # mono samples
    role: Role

    @property
    def duration(self) -> float:
        return len(self.audio) / 44100  # will be divided by actual sr at assembly

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration


# ---------------------------------------------------------------------------
# Telephone Line — delay + attenuation model
# ---------------------------------------------------------------------------

class TelephoneLine:
    """Models one-way propagation delay and attenuation."""

    def __init__(self, config: HandshakeConfig):
        self.delay_s = config.line_delay_ms / 1000.0
        self.atten = 10 ** (config.line_attenuation_db / 20.0)

    def deliver_time(self, tx_time: float) -> float:
        """When a signal sent at tx_time arrives at the other end."""
        return tx_time + self.delay_s

    def attenuate(self, audio: np.ndarray) -> np.ndarray:
        return audio * self.atten


# ---------------------------------------------------------------------------
# DSP Toolkit — all synthesis methods extracted from V34Generator
# ---------------------------------------------------------------------------

class DSPToolkit:
    """Pure-function audio synthesis methods shared by both modems."""

    # Probing phase frequencies with their phase offsets (from V.34 spec)
    PROBING_PHASES = {
        150: 0, 300: 180, 450: 0, 600: 0, 750: 0, 1050: 0, 1350: 0,
        1500: 0, 1650: 180, 1950: 0, 2100: 0, 2250: 180, 2550: 0,
        2700: 180, 2850: 0, 3000: 180, 3150: 180, 3300: 180, 3450: 180,
        3600: 0, 3750: 0,
    }

    DTMF_TABLE = {
        "1": (697, 1209), "2": (697, 1336), "3": (697, 1477),
        "4": (770, 1209), "5": (770, 1336), "6": (770, 1477),
        "7": (852, 1209), "8": (852, 1336), "9": (852, 1477),
        "0": (941, 1336),
    }

    # V.21 FSK frequencies
    V21_LOW_MARK, V21_LOW_SPACE = 1180, 1080
    V21_HIGH_MARK, V21_HIGH_SPACE = 1850, 1650
    V21_BAUD = 300

    # V.34 carrier frequencies
    FC_CALL = 1829
    FC_ANS = 1920

    # INFO carrier frequencies
    INFO_FC_CALL = 1200   # Tone B
    INFO_FC_ANS = 2400    # Tone A
    GUARD_TONE = 1800

    SYMBOLS_PER_SEC = 3000
    INFO_BAUD = 600

    def __init__(self, sr: int):
        self.sr = sr
        self.T = 1.0 / self.SYMBOLS_PER_SEC   # symbol period

    # --- helpers ---

    def silence(self, duration: float) -> np.ndarray:
        return np.zeros(int(duration * self.sr))

    def apply_fade(self, sig: np.ndarray, fade_ms: float = 2.0) -> np.ndarray:
        n = int(self.sr * fade_ms / 1000.0)
        if n <= 1 or len(sig) < 2 * n:
            return sig
        ramp = np.linspace(0, 1, n)
        sig = sig.copy()
        sig[:n] *= ramp
        sig[-n:] *= ramp[::-1]
        return sig

    def get_rrc_filter(self, sps: int, span: int = 8, alpha: float = 0.75) -> np.ndarray:
        t = np.arange(-span * sps / 2, span * sps / 2 + 1) / sps
        h = np.zeros_like(t)
        for i, ti in enumerate(t):
            if ti == 0:
                h[i] = 1 - alpha + 4 * alpha / np.pi
            elif alpha != 0 and abs(ti) == 1 / (4 * alpha):
                h[i] = (alpha / np.sqrt(2)) * (
                    ((1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha)))
                    + ((1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha)))
                )
            else:
                num = np.sin(np.pi * ti * (1 - alpha)) + 4 * alpha * ti * np.cos(np.pi * ti * (1 + alpha))
                den = np.pi * ti * (1 - (4 * alpha * ti) ** 2)
                h[i] = num / den
        return h / np.sqrt(np.sum(h ** 2))

    # --- DTMF ---

    def gen_dtmf(self, digits: str, digit_dur: float, pause_dur: float,
                 volume: float) -> np.ndarray:
        segments = []
        pause = self.silence(pause_dur)
        for i, d in enumerate(digits):
            t = np.arange(int(digit_dur * self.sr)) / self.sr
            f1, f2 = self.DTMF_TABLE[d]
            tone = volume * 0.5 * (np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t))
            segments.append(self.apply_fade(tone))
            if i < len(digits) - 1:
                segments.append(pause)
        return np.concatenate(segments)

    # --- Dial / ring ---

    def gen_dialtone(self, duration: float, volume: float, freq: float = 425.0) -> np.ndarray:
        t = np.arange(int(duration * self.sr)) / self.sr
        return self.apply_fade(volume * np.sin(2 * np.pi * freq * t))

    def gen_ringback(self, on_s: float, off_s: float, num_rings: int,
                     volume: float, freq: float = 425.0) -> np.ndarray:
        t = np.arange(int(on_s * self.sr)) / self.sr
        burst = np.sin(2 * np.pi * freq * t) + 0.12 * np.sin(4 * np.pi * freq * t)
        burst = self.apply_fade(burst / np.max(np.abs(burst)) * volume, fade_ms=20)
        cycle = np.concatenate([burst, self.silence(off_s)])
        total = np.tile(cycle, num_rings)
        return total[:len(total)]  # trim if needed

    # --- ANSam ---

    def gen_ansam(self, duration: float, volume: float) -> np.ndarray:
        t = np.arange(int(duration * self.sr)) / self.sr
        carrier = np.cos(2 * np.pi * 2100 * t)
        rev = np.tanh(100 * np.sin(2 * np.pi * (1 / 0.9) * t))
        am = 1 + 0.2 * np.sin(2 * np.pi * 15 * t)
        return self.apply_fade(volume * carrier * rev * am, fade_ms=25.0)

    # --- V.21 GFSK ---

    def gen_v21_gfsk(self, bits: str, channel: str = "LOW",
                     volume: float = 0.3,
                     initial_phase: float = 0.0) -> tuple[np.ndarray, float]:
        if channel == "LOW":
            f_mark, f_space = self.V21_LOW_MARK, self.V21_LOW_SPACE
        else:
            f_mark, f_space = self.V21_HIGH_MARK, self.V21_HIGH_SPACE
        center = (f_mark + f_space) / 2.0
        dev = (f_mark - f_space) / 2.0
        spb = int(self.sr / self.V21_BAUD)
        bv = np.array([1.0 if b == "1" else -1.0 for b in bits])
        freq_traj = np.repeat(bv, spb)
        smooth = gaussian_filter1d(freq_traj, sigma=0.5 * spb)
        inst_freq = center + smooth * dev
        dph = 2 * np.pi * inst_freq / self.sr
        phases = np.cumsum(dph) + initial_phase
        audio = volume * np.sin(phases)
        return self.apply_fade(audio, fade_ms=5.0), phases[-1] % (2 * np.pi)

    # --- V.8 frame encoding ---

    def encode_v8_frame(self, data_bits: str) -> str:
        preamble = "1" * 10
        sync = "0000001111"
        return preamble + sync + data_bits

    def gen_v21_repeated(self, frame_bits: str, repeats: int,
                         channel: str, volume: float) -> np.ndarray:
        full = frame_bits * repeats
        audio, _ = self.gen_v21_gfsk(full, channel=channel, volume=volume)
        return self.apply_fade(audio)

    # --- INFO DPSK ---

    def gen_info_dpsk(self, bits: str, carrier_freq: float,
                      volume: float = 0.25, add_guard: bool = False,
                      initial_phase: float = 0.0) -> tuple[np.ndarray, float]:
        spb = int(self.sr / self.INFO_BAUD)
        symbols = []
        state = 1.0
        for b in bits:
            if b == "1":
                state *= -1.0
            symbols.append(state)
        up = np.zeros(len(symbols) * spb)
        up[::spb] = symbols
        rrc = self.get_rrc_filter(spb, span=10, alpha=0.75)
        env = np.convolve(up, rrc, mode="same")
        t = np.arange(len(env)) / self.sr
        mod = env * np.cos(2 * np.pi * carrier_freq * t + initial_phase) * volume
        if add_guard:
            mod += (volume * 0.45) * np.cos(2 * np.pi * self.GUARD_TONE * t)
        dur = len(env) / self.sr
        new_ph = (initial_phase + 2 * np.pi * carrier_freq * dur) % (2 * np.pi)
        return mod, new_ph

    # --- Tone with optional phase reversal ---

    def gen_tone(self, freq: float, dur1: float, dur2: float = 0.0,
                 initial_phase: float = 0.0, volume: float = 0.3,
                 guard_freq: float = 0.0, guard_phase: float = 0.0,
                 transition_ms: float = 1.5) -> tuple[np.ndarray, float, float]:
        n1 = int(round(dur1 * self.sr))
        n2 = int(round(dur2 * self.sr))
        n = n1 + n2
        t = np.arange(n) / self.sr
        carrier = volume * np.cos(2 * np.pi * freq * t + initial_phase)

        if n2 > 0:
            env = np.ones(n, dtype=np.float64)
            trans = max(2, min(int(round((transition_ms / 1000.0) * self.sr)), n))
            start = max(0, n1 - trans // 2)
            end = min(n, start + trans)
            env[start:end] = np.cos(np.linspace(0, np.pi, end - start, endpoint=False))
            env[end:] = -1.0
            signal = carrier * env
        else:
            signal = carrier

        new_gp = guard_phase
        if guard_freq > 0:
            signal += volume * np.cos(2 * np.pi * guard_freq * t + guard_phase)
            new_gp = (guard_phase + 2 * np.pi * guard_freq * (n / self.sr)) % (2 * np.pi)

        ph = (initial_phase + 2 * np.pi * freq * (n / self.sr)) % (2 * np.pi)
        if n2 > 0:
            ph = (ph + np.pi) % (2 * np.pi)
        return signal, ph, new_gp

    # --- Probing ---

    def gen_probing(self, duration: float, volume: float) -> np.ndarray:
        t = np.arange(int(duration * self.sr)) / self.sr
        sig = np.zeros_like(t)
        tones = [f for f in range(150, 3900, 150)
                 if f not in (900, 1200, 1800, 2400)]
        for f in tones:
            p_rad = np.radians(self.PROBING_PHASES.get(f, 0))
            sig += np.cos(2 * np.pi * f * t + p_rad)
        return self.apply_fade((sig / len(tones)) * volume, fade_ms=20)

    # --- QAM training ---

    def gen_qam(self, bit_stream: list[int], fc: float, mode: str,
                zn_start: int = 0,
                volume: float = 0.3) -> tuple[np.ndarray, int]:
        from v34_modem_handshake import V34Scrambler
        try:
            scrambler = V34Scrambler(mode)
        except Exception:
            scrambler = _V34Scrambler(mode)

        pairs = [bit_stream[i:i + 2] for i in range(0, len(bit_stream), 2)]
        num = len(pairs)
        sps = int(self.sr / self.SYMBOLS_PER_SEC)
        up_i = np.zeros(num * sps)
        up_q = np.zeros(num * sps)
        zn = zn_start
        for n, bits in enumerate(pairs):
            i1 = scrambler.process_bit(int(bits[0]))
            i2 = scrambler.process_bit(int(bits[1]))
            zn = (2 * i2 + i1 + zn) % 4
            phase = (np.pi / 4.0) - (zn * np.pi / 2.0)
            up_i[n * sps] = np.cos(phase)
            up_q[n * sps] = np.sin(phase)

        rrc = self.get_rrc_filter(sps, span=16, alpha=0.25)
        si = np.convolve(up_i, rrc, mode="same")
        sq = np.convolve(up_q, rrc, mode="same")
        t = np.arange(len(si)) / self.sr
        audio = (si * np.cos(2 * np.pi * fc * t)
                 - sq * np.sin(2 * np.pi * fc * t)) * volume
        return audio, zn


# Fallback scrambler if import fails
class _V34Scrambler:
    def __init__(self, mode="call"):
        self.sr = np.zeros(24, dtype=int)
        self.mode = mode

    def process_bit(self, inp):
        a, b = (17, 22) if self.mode == "call" else (4, 22)
        out = int(inp) ^ self.sr[a] ^ self.sr[b]
        self.sr = np.roll(self.sr, 1)
        self.sr[0] = out
        return out


# ---------------------------------------------------------------------------
# Modem — base class holding DSP + phase tracking
# ---------------------------------------------------------------------------

class Modem:
    """Base for CallerModem / AnswererModem."""

    # INFO bit patterns (from V.34 spec)
    INFO0C_BITS = "111101110010111111111000101000101110110001111011"
    INFO0A_BITS = "111101110010101111111000010001000111110110011111"
    INFO1C_BITS = ("0111101110010000110000000001100011000010111000"
                   "010111000010111000010000101010100100100000000011001010100010000111")
    INFO1A_BITS = ("11110111001010000000000000000000000111100100"
                   "001011000000000000010011011000011011111")

    # V.8 payloads
    CM_PAYLOAD = ("0100000111" "0101001101" "0110010001"
                  "0001010011" "0010101001" "0101100001" "0111001001")
    JM_PAYLOAD = ("0100000111" "0101001101" "0110010001"
                  "0000010011" "0111000101" "0101100001" "0101001001")
    CJ_PAYLOAD = "0000000001"

    # Training patterns
    J_PATTERN = [0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1]
    JB_PATTERN = [1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1]

    def __init__(self, role: Role, config: HandshakeConfig, dsp: DSPToolkit):
        self.role = role
        self.cfg = config
        self.dsp = dsp
        self.state = ModemState.IDLE
        self.clock: float = 0.0
        self.signals: list[Signal] = []
        # Phase continuity trackers
        self.carrier_phase: float = np.pi / 4
        self.guard_phase: float = 0.0
        self.info_phase: float = 0.0
        self.qam_zn: int = 0
        # Training pass counter (for S→S̄→MD→S→S̄→PP sequence)
        self._train_pass: int = 0

    @property
    def fc(self) -> float:
        return DSPToolkit.FC_CALL if self.role == Role.CALLER else DSPToolkit.FC_ANS

    @property
    def info_fc(self) -> float:
        return DSPToolkit.INFO_FC_CALL if self.role == Role.CALLER else DSPToolkit.INFO_FC_ANS

    @property
    def mode_str(self) -> str:
        return "call" if self.role == Role.CALLER else "ans"

    def _emit(self, sig_type: SignalType, audio: np.ndarray):
        """Place a signal on our timeline at current clock."""
        self.signals.append(Signal(sig_type, self.clock, audio, self.role))
        self.clock += len(audio) / self.dsp.sr

    def _emit_silence(self, duration: float):
        if duration > 0:
            self._emit(SignalType.SILENCE, self.dsp.silence(duration))


# ---------------------------------------------------------------------------
# Answerer Modem
# ---------------------------------------------------------------------------

class AnswererModem(Modem):

    def __init__(self, config: HandshakeConfig, dsp: DSPToolkit):
        super().__init__(Role.ANSWERER, config, dsp)

    def run_ringing(self, ring_start_time: float):
        """Generate ringback tone. Called when the line rings."""
        self.state = ModemState.RINGING
        self.clock = ring_start_time
        rb = self.dsp.gen_ringback(
            self.cfg.ring_on_s, self.cfg.ring_off_s,
            self.cfg.num_rings, self.cfg.vol_ringback,
        )
        self._emit(SignalType.RINGBACK, rb)
        self._emit_silence(self.cfg.post_ring_silence_s)

    def run_v8_ansam(self, start_time: float = None):
        """Phase 1: send ANSam."""
        self.state = ModemState.V8_ANSAM
        if start_time is not None:
            self.clock = start_time
        audio = self.dsp.gen_ansam(self.cfg.ansam_duration_s, self.cfg.vol_ansam)
        self._emit(SignalType.ANSAM, audio)

    def run_v8_jm(self):
        """Phase 1: send JM (V.21 high channel)."""
        self.state = ModemState.V8_JM
        jm_frame = self.dsp.encode_v8_frame(self.JM_PAYLOAD)
        audio = self.dsp.gen_v21_repeated(jm_frame, self.cfg.jm_repeats,
                                          "HIGH", self.cfg.vol_v21)
        self._emit(SignalType.V21_JM, audio)

    def run_phase2(self):
        """Phase 2: INFO0a → Tone A → L1 → L2 → Tone A' → L1 → L2 → INFO1a."""
        cfg = self.cfg
        d = self.dsp

        # INFO0a
        self.state = ModemState.PH2_INFO0
        info0, self.info_phase = d.gen_info_dpsk(
            self.INFO0A_BITS, d.INFO_FC_ANS,
            volume=cfg.vol_info, add_guard=True,
        )
        self._emit(SignalType.INFO0, info0)

        # Tone A with reversal
        self.state = ModemState.PH2_TONE_AB
        tone_a, self.info_phase, self.guard_phase = d.gen_tone(
            d.INFO_FC_ANS, cfg.tone_ab_dur1_s, cfg.tone_ab_dur2_s,
            initial_phase=self.info_phase,
            volume=cfg.vol_info * 0.88,
            guard_freq=d.GUARD_TONE,
        )
        self._emit(SignalType.TONE_A, d.apply_fade(tone_a, fade_ms=5.0))

        # Short Tone A continuation
        ta10, self.info_phase, self.guard_phase = d.gen_tone(
            d.INFO_FC_ANS, 0.01,
            initial_phase=self.info_phase,
            volume=cfg.vol_info * 0.88,
            guard_freq=d.GUARD_TONE,
            guard_phase=self.guard_phase,
        )
        self._emit(SignalType.TONE_A, ta10)

        # L1 probing
        self.state = ModemState.PH2_L1
        l1 = d.gen_probing(cfg.l1_duration_s, cfg.vol_probing)
        self._emit(SignalType.L1_PROBE, l1)

        # L2 probing
        self.state = ModemState.PH2_L2
        l2 = d.gen_probing(cfg.l2_duration_s, cfg.vol_probing)
        self._emit(SignalType.L2_PROBE, l2)

        # Tone A2 with reversal
        self.state = ModemState.PH2_TONE_AB_2
        ta2r, self.info_phase, self.guard_phase = d.gen_tone(
            d.INFO_FC_ANS, 0.05, 0.01,
            initial_phase=self.info_phase,
            volume=cfg.vol_info * 0.88,
            guard_freq=d.GUARD_TONE,
            guard_phase=self.guard_phase,
        )
        self._emit(SignalType.TONE_A, d.apply_fade(ta2r, fade_ms=5.0))

        # Wait while caller does L1+L2
        self._emit_silence(cfg.l1_duration_s + cfg.l2_duration_s)

        # Tone A2 continuation
        ta2, self.info_phase, self.guard_phase = d.gen_tone(
            d.INFO_FC_ANS, 0.25,
            initial_phase=self.info_phase,
            volume=cfg.vol_info * 0.88,
            guard_freq=d.GUARD_TONE,
            guard_phase=self.guard_phase,
        )
        self._emit(SignalType.TONE_A, d.apply_fade(ta2, fade_ms=5.0))

        # INFO1a
        self.state = ModemState.PH2_INFO1
        info1, _ = d.gen_info_dpsk(
            self.INFO1A_BITS, d.INFO_FC_ANS,
            volume=cfg.vol_info, add_guard=True,
            initial_phase=self.info_phase,
        )
        self._emit(SignalType.INFO0, d.apply_fade(info1))

    def run_phase3(self, is_retrain: bool = False):
        """Phase 3: S → S̄ → MD → S → S̄ → PP → TRN → J."""
        cfg = self.cfg
        d = self.dsp
        T = d.T

        self._emit_silence(0.07)

        # First S + S-bar
        self.state = ModemState.PH3_S1
        s1, self.carrier_phase, self.guard_phase = d.gen_tone(
            self.fc, cfg.s_symbols * T, cfg.s_bar_symbols * T,
            initial_phase=self.carrier_phase,
        )
        self._emit(SignalType.TONE_S, s1)

        # MD
        self.state = ModemState.PH3_MD
        md, self.carrier_phase, _ = d.gen_tone(
            self.fc, cfg.md_symbols * T,
            initial_phase=self.carrier_phase,
        )
        self._emit(SignalType.TONE_MD, md)

        # Second S + S-bar
        self.state = ModemState.PH3_S2
        s2, self.carrier_phase, _ = d.gen_tone(
            self.fc, cfg.s_symbols * T, cfg.s_bar_symbols * T,
            initial_phase=self.carrier_phase,
        )
        self._emit(SignalType.TONE_S, s2)

        # PP
        self.state = ModemState.PH3_PP
        pp, self.carrier_phase, _ = d.gen_tone(
            self.fc, cfg.pp_symbols * T,
            initial_phase=self.carrier_phase,
        )
        self._emit(SignalType.TONE_PP, pp)

        # TRN
        self.state = ModemState.PH3_TRN
        trn_sym = cfg.retrain_trn_symbols if is_retrain else cfg.trn_symbols_ans
        trn, self.qam_zn = d.gen_qam(
            [1] * (trn_sym * 2), self.fc, self.mode_str,
            volume=cfg.vol_qam,
        )
        self._emit(SignalType.QAM_TRN, trn)

        # J
        self.state = ModemState.PH3_J
        j_bits = self.J_PATTERN * cfg.j_repeats
        j_audio, self.qam_zn = d.gen_qam(
            j_bits, self.fc, self.mode_str,
            zn_start=self.qam_zn, volume=cfg.vol_qam,
        )
        self._emit(SignalType.QAM_J, j_audio)

    def run_phase4(self, is_retrain: bool = False):
        """Phase 4: final bidirectional TRN."""
        self.state = ModemState.PH4_TRN
        cfg = self.cfg
        sym = cfg.retrain_trn_symbols if is_retrain else cfg.final_trn_symbols
        trn, self.qam_zn = self.dsp.gen_qam(
            [1] * (sym * 2), self.fc, self.mode_str,
            volume=cfg.vol_qam,
        )
        self._emit(SignalType.QAM_TRN, trn)

    def run_data(self, duration: float = None):
        """Data mode: scrambled QAM."""
        self.state = ModemState.DATA
        dur = duration or self.cfg.data_duration_s
        num_bits = int(dur * self.dsp.SYMBOLS_PER_SEC) * 2
        data, self.qam_zn = self.dsp.gen_qam(
            [1] * num_bits, self.fc, self.mode_str,
            zn_start=self.qam_zn, volume=self.cfg.vol_qam,
        )
        self._emit(SignalType.QAM_DATA, data)


# ---------------------------------------------------------------------------
# Caller Modem
# ---------------------------------------------------------------------------

class CallerModem(Modem):

    def __init__(self, config: HandshakeConfig, dsp: DSPToolkit):
        super().__init__(Role.CALLER, config, dsp)

    def run_dialing(self):
        """Pre-connect: dial tone then DTMF digits."""
        self.state = ModemState.DIALING
        # Dial tone is on answerer side, but we emit DTMF on caller side
        dtmf = self.dsp.gen_dtmf(
            self.cfg.dial_digits,
            self.cfg.dtmf_digit_dur,
            self.cfg.dtmf_pause_dur,
            self.cfg.vol_dtmf,
        )
        self._emit(SignalType.DTMF, dtmf)

    def run_wait_for_answer(self, wait_duration: float):
        """Silence while waiting for ringback + answer."""
        self.state = ModemState.WAIT_ANSWER
        self._emit_silence(wait_duration)

    def run_v8_cm(self):
        """Phase 1: send CM (V.21 low channel)."""
        self.state = ModemState.V8_CM
        cm_frame = self.dsp.encode_v8_frame(self.CM_PAYLOAD)
        audio = self.dsp.gen_v21_repeated(cm_frame, self.cfg.cm_repeats,
                                          "LOW", self.cfg.vol_v21)
        self._emit(SignalType.V21_CM, audio)

    def run_v8_cj(self):
        """Phase 1: send CJ."""
        self.state = ModemState.V8_CJ
        audio = self.dsp.gen_v21_repeated(self.CJ_PAYLOAD, self.cfg.cj_repeats,
                                          "LOW", self.cfg.vol_v21)
        self._emit(SignalType.V21_CJ, audio)

    def run_phase2(self):
        """Phase 2: INFO0c → Tone B → wait → Tone B → L1 → L2 → INFO1c."""
        cfg = self.cfg
        d = self.dsp

        self._emit_silence(0.07)

        # INFO0c
        self.state = ModemState.PH2_INFO0
        info0, self.info_phase = d.gen_info_dpsk(
            self.INFO0C_BITS, d.INFO_FC_CALL,
            volume=cfg.vol_info,
        )
        self._emit(SignalType.INFO0, info0)

        # Tone B with reversal
        self.state = ModemState.PH2_TONE_AB
        tb, self.info_phase, _ = d.gen_tone(
            d.INFO_FC_CALL, cfg.tone_ab_dur1_s, cfg.tone_ab_dur2_s,
            initial_phase=self.info_phase,
        )
        self._emit(SignalType.TONE_B, d.apply_fade(tb, fade_ms=5.0))

        # Wait while answerer does L1+L2
        self._emit_silence(cfg.l1_duration_s + cfg.l2_duration_s + 0.02)

        # Tone B again
        tone_b2, self.info_phase, _ = d.gen_tone(
            d.INFO_FC_CALL, cfg.tone_ab_dur1_s, cfg.tone_ab_dur2_s,
            initial_phase=self.info_phase,
        )
        self._emit(SignalType.TONE_B, d.apply_fade(tone_b2, fade_ms=5.0))

        # L1 probing
        self.state = ModemState.PH2_L1_2
        l1 = d.gen_probing(cfg.l1_duration_s, cfg.vol_probing * 3.0)
        self._emit(SignalType.L1_PROBE, l1)

        # L2 probing
        self.state = ModemState.PH2_L2_2
        l2 = d.gen_probing(cfg.l2_duration_s, cfg.vol_probing)
        self._emit(SignalType.L2_PROBE, l2)

        # INFO1c
        self.state = ModemState.PH2_INFO1
        info1, _ = d.gen_info_dpsk(
            self.INFO1C_BITS, d.INFO_FC_CALL,
            volume=cfg.vol_info,
            initial_phase=self.info_phase,
        )
        self._emit(SignalType.INFO0, d.apply_fade(info1))

    def run_phase3(self, is_retrain: bool = False):
        """Phase 3: wait for answerer's training, then S → S̄ → PP → TRN → J → J'."""
        cfg = self.cfg
        d = self.dsp
        T = d.T

        # S + S-bar (caller doesn't do MD)
        self.state = ModemState.PH3_S1
        s1, self.carrier_phase, _ = d.gen_tone(
            self.fc, cfg.s_symbols * T, cfg.s_bar_symbols * T,
            initial_phase=self.carrier_phase,
        )
        self._emit(SignalType.TONE_S, s1)

        # PP
        self.state = ModemState.PH3_PP
        pp, self.carrier_phase, _ = d.gen_tone(
            self.fc, cfg.pp_symbols * T,
            initial_phase=self.carrier_phase,
        )
        self._emit(SignalType.TONE_PP, pp)

        # TRN
        self.state = ModemState.PH3_TRN
        trn_sym = cfg.retrain_trn_symbols if is_retrain else cfg.trn_symbols_call
        trn, self.qam_zn = d.gen_qam(
            [1] * (trn_sym * 2), self.fc, self.mode_str,
            volume=cfg.vol_qam,
        )
        self._emit(SignalType.QAM_TRN, trn)

        # J
        self.state = ModemState.PH3_J
        j_bits = self.J_PATTERN * cfg.j_repeats
        j_audio, self.qam_zn = d.gen_qam(
            j_bits, self.fc, self.mode_str,
            zn_start=self.qam_zn, volume=cfg.vol_qam,
        )
        self._emit(SignalType.QAM_J, j_audio)

        # J' (caller only)
        self.state = ModemState.PH3_J_PRIME
        jp_bits = self.JB_PATTERN * cfg.j_prime_repeats
        jp_audio, self.qam_zn = d.gen_qam(
            jp_bits, self.fc, self.mode_str,
            zn_start=self.qam_zn, volume=cfg.vol_qam,
        )
        self._emit(SignalType.QAM_J_PRIME, jp_audio)

    def run_phase4(self, is_retrain: bool = False):
        """Phase 4: final bidirectional TRN."""
        self.state = ModemState.PH4_TRN
        cfg = self.cfg
        sym = cfg.retrain_trn_symbols if is_retrain else cfg.final_trn_symbols
        # Caller sends final TRN on answerer's carrier (crossover)
        trn, self.qam_zn = self.dsp.gen_qam(
            [1] * (sym * 2), DSPToolkit.FC_ANS, self.mode_str,
            zn_start=self.qam_zn, volume=cfg.vol_qam,
        )
        self._emit(SignalType.QAM_TRN, trn)

    def run_data(self, duration: float = None):
        """Data mode: scrambled QAM."""
        self.state = ModemState.DATA
        dur = duration or self.cfg.data_duration_s
        num_bits = int(dur * self.dsp.SYMBOLS_PER_SEC) * 2
        data, self.qam_zn = self.dsp.gen_qam(
            [1] * num_bits, self.fc, self.mode_str,
            zn_start=self.qam_zn, volume=self.cfg.vol_qam,
        )
        self._emit(SignalType.QAM_DATA, data)


# ---------------------------------------------------------------------------
# Handshake Simulator — orchestrator
# ---------------------------------------------------------------------------

class HandshakeSimulator:
    """
    Orchestrates the interaction between CallerModem and AnswererModem
    through a TelephoneLine, producing stereo audio output.
    """

    def __init__(self, config: HandshakeConfig = None):
        self.cfg = config or HandshakeConfig()
        self.dsp = DSPToolkit(self.cfg.sample_rate)
        self.line = TelephoneLine(self.cfg)
        self.caller = CallerModem(self.cfg, self.dsp)
        self.answerer = AnswererModem(self.cfg, self.dsp)

    def _run_initial_connect(self):
        """Run the full initial handshake: Phases 1 through 4."""
        cfg = self.cfg
        line = self.line

        # --- Pre-connect ---
        # 1) Caller picks up, hears dial tone from the network
        self.caller.clock = 0.0
        self.answerer.clock = 0.0
        dialtone = self.dsp.gen_dialtone(cfg.dialtone_pre, cfg.vol_dialtone)
        self.answerer._emit(SignalType.DIALTONE, dialtone)
        # Caller is silent during dial tone
        self.caller._emit_silence(cfg.dialtone_pre)

        # 2) Caller dials DTMF digits (dial tone stops when first digit pressed)
        self.caller.run_dialing()
        # Network side is silent during DTMF
        self.answerer._emit_silence(self.caller.clock - self.answerer.clock)

        # 3) Post-dial pause before ringback
        post_dial_pause = 1.5
        self.caller._emit_silence(post_dial_pause)
        self.answerer._emit_silence(post_dial_pause)

        # 4) Ringback — caller hears it, answerer generates it
        ring_start = self.answerer.clock
        self.answerer.run_ringing(ring_start)

        # Caller waits (hears ringback on ans channel) through the ring period
        ring_total = (cfg.ring_on_s + cfg.ring_off_s) * cfg.num_rings + cfg.post_ring_silence_s
        self.caller.run_wait_for_answer(ring_total)

        # --- Phase 1: V.8 ---
        # Answerer picks up → sends ANSam
        ansam_start = self.answerer.clock
        self.answerer.run_v8_ansam()

        # Caller detects ANSam after line delay, then sends CM
        # CM starts partway through ANSam (caller detects ANSam quickly)
        cm_delay = line.delay_s + 0.8  # 0.8s to detect ANSam
        self.caller.clock = ansam_start + cm_delay
        self.caller.run_v8_cm()

        # Answerer detects CM → stops ANSam (already done by duration) → small gap → JM
        # JM starts after ANSam ends + transition silence
        self.answerer._emit_silence(0.1)
        self.answerer.run_v8_jm()

        # Caller detects JM → sends CJ
        self.caller.run_v8_cj()

        # --- Phase 2: Probing and Ranging ---
        # Both enter Phase 2 simultaneously (roughly)
        # Synchronize: both start Phase 2 at the later of the two clocks + delay
        ph2_start = max(self.caller.clock, self.answerer.clock) + line.delay_s
        self.caller.clock = ph2_start
        self.answerer.clock = ph2_start
        self.caller.run_phase2()
        self.answerer.run_phase2()

        # --- Phase 3: Training ---
        # Answerer starts first; caller waits then follows
        ph3_start = max(self.caller.clock, self.answerer.clock) + line.delay_s * 2
        self.answerer.clock = ph3_start
        self.answerer.run_phase3()

        # Caller starts Phase 3 after answerer's preamble is received
        ans_preamble_end = ph3_start + self._answerer_preamble_duration()
        self.caller.clock = ans_preamble_end + line.delay_s
        self.caller.run_phase3()

        # --- Phase 4: Final training ---
        # Both send final TRN simultaneously
        ph4_start = max(self.caller.clock, self.answerer.clock) + line.delay_s
        # Answerer waits for caller's J' to arrive
        ans_wait = ph4_start - self.answerer.clock
        if ans_wait > 0:
            self.answerer._emit_silence(ans_wait)
        self.answerer.run_phase4()

        self.caller.run_phase4()

    def _answerer_preamble_duration(self) -> float:
        """Duration of answerer's S + S̄ + MD + S + S̄ + PP before TRN."""
        T = self.dsp.T
        c = self.cfg
        return (c.s_symbols + c.s_bar_symbols + c.md_symbols
                + c.s_symbols + c.s_bar_symbols + c.pp_symbols) * T + 0.07

    def _run_data_burst(self, duration: float):
        """Both modems transmit data simultaneously."""
        sync = max(self.caller.clock, self.answerer.clock)
        self.caller.clock = sync
        self.answerer.clock = sync
        self.caller.run_data(duration)
        self.answerer.run_data(duration)

    def _run_retrain(self, retrain_type: str):
        """Execute a retrain sequence."""
        line = self.line

        if retrain_type == "full":
            # Full retrain: re-do Phase 2 + 3 + 4
            ph2_start = max(self.caller.clock, self.answerer.clock) + line.delay_s
            self.caller.clock = ph2_start
            self.answerer.clock = ph2_start
            self.caller.run_phase2()
            self.answerer.run_phase2()

        # Phase 3 (both full and short retrains)
        ph3_start = max(self.caller.clock, self.answerer.clock) + line.delay_s * 2
        self.answerer.clock = ph3_start
        self.answerer.run_phase3(is_retrain=True)

        ans_preamble_end = ph3_start + self._answerer_preamble_duration()
        self.caller.clock = ans_preamble_end + line.delay_s
        self.caller.run_phase3(is_retrain=True)

        # Phase 4
        ph4_start = max(self.caller.clock, self.answerer.clock) + line.delay_s
        ans_wait = ph4_start - self.answerer.clock
        if ans_wait > 0:
            self.answerer._emit_silence(ans_wait)
        self.answerer.run_phase4(is_retrain=True)
        self.caller.run_phase4(is_retrain=True)

    def run(self) -> tuple[np.ndarray, int]:
        """
        Run the full simulation.
        Returns (stereo_audio, sample_rate).
        """
        cfg = self.cfg
        print("=== V.34 State Machine Handshake Simulator ===")
        print(f"Line delay: {cfg.line_delay_ms:.1f} ms  |  Retrains: {cfg.num_retrains}")

        # Initial connect
        print("Phase 1-4: Initial handshake...")
        self._run_initial_connect()

        # Data + retrains
        for i in range(cfg.num_retrains):
            print(f"Data burst before retrain {i + 1}...")
            self._run_data_burst(cfg.time_before_retrain_s)
            print(f"Retrain {i + 1}/{cfg.num_retrains} ({cfg.retrain_type})...")
            self._run_retrain(cfg.retrain_type)

        # Final data burst
        print("Final data burst...")
        self._run_data_burst(cfg.data_duration_s)

        # Trailing silence
        sync = max(self.caller.clock, self.answerer.clock)
        self.caller.clock = sync
        self.answerer.clock = sync
        self.caller._emit_silence(0.5)
        self.answerer._emit_silence(0.5)

        # Assemble stereo
        print("Assembling stereo audio...")
        return self._assemble(), cfg.sample_rate

    def _assemble(self) -> np.ndarray:
        """Mix all signals into a stereo buffer."""
        sr = self.cfg.sample_rate
        all_signals = self.caller.signals + self.answerer.signals

        if not all_signals:
            return np.zeros((sr, 2))

        total_dur = max(s.start_time + len(s.audio) / sr for s in all_signals)
        total_samples = int(total_dur * sr) + sr  # +1s padding
        stereo = np.zeros((total_samples, 2))

        for sig in all_signals:
            start_idx = int(sig.start_time * sr)
            end_idx = start_idx + len(sig.audio)
            if end_idx > total_samples:
                end_idx = total_samples
                audio = sig.audio[:end_idx - start_idx]
            else:
                audio = sig.audio

            channel = 0 if sig.role == Role.CALLER else 1

            # Apply line attenuation for signals that cross the line
            # (heard by the other side — but for our stereo output,
            #  each modem's own signal goes to its own channel unattenuated)
            stereo[start_idx:end_idx, channel] += audio

        # Trim trailing silence
        max_abs = np.max(np.abs(stereo), axis=1)
        last_nonzero = np.max(np.where(max_abs > 1e-8)[0]) if np.any(max_abs > 1e-8) else 0
        stereo = stereo[:last_nonzero + int(0.5 * sr)]

        # Normalize
        peak = np.max(np.abs(stereo))
        if peak > 0:
            stereo = stereo / peak * 0.95

        return stereo

    def save_wav(self, filename: str):
        """Run simulation and save to WAV file."""
        audio, sr = self.run()
        audio_int16 = (audio * 32767).astype(np.int16)
        wavfile.write(filename, sr, audio_int16)
        duration = len(audio) / sr
        print(f"Saved '{filename}' ({duration:.1f}s, {sr} Hz, stereo)")

    def print_timeline(self):
        """Print a textual timeline of all signals."""
        all_sigs = sorted(
            self.caller.signals + self.answerer.signals,
            key=lambda s: s.start_time,
        )
        print(f"\n{'Time':>8s}  {'Dur':>6s}  {'Side':<6s}  Signal")
        print("-" * 50)
        for s in all_sigs:
            if s.signal_type == SignalType.SILENCE:
                continue
            dur = len(s.audio) / self.cfg.sample_rate
            side = "CALL" if s.role == Role.CALLER else "ANS"
            print(f"{s.start_time:8.3f}  {dur:6.3f}  {side:<6s}  {s.signal_type.value}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="V.34 Modem Handshake Simulator with dual state machines",
    )
    p.add_argument("output", nargs="?", default="v34_sim_handshake.wav",
                   help="Output WAV filename (default: v34_sim_handshake.wav)")
    p.add_argument("--line-delay", type=float, default=25.0,
                   help="One-way line delay in ms (default: 25)")
    p.add_argument("--retrains", type=int, default=2,
                   help="Number of retrains (default: 1)")
    p.add_argument("--retrain-type", choices=["full", "short"], default="full",
                   help="Retrain type: full (Phase 2+) or short (Phase 3+)")
    p.add_argument("--data-duration", type=float, default=2.0,
                   help="Data burst duration in seconds (default: 2.0)")
    p.add_argument("--retrain-interval", type=float, default=2.0,
                   help="Data time before each retrain in seconds (default: 2.0)")
    p.add_argument("--rings", type=int, default=1,
                   help="Number of rings before answer (default: 1)")
    p.add_argument("--digits", type=str, default="84959622403",
                   help="Phone number to dial")
    p.add_argument("--sample-rate", type=int, default=44100,
                   help="Sample rate (default: 44100)")
    p.add_argument("--trn-ans", type=int, default=5000,
                   help="Answerer TRN symbols (default: 5000)")
    p.add_argument("--trn-call", type=int, default=7000,
                   help="Caller TRN symbols (default: 7000)")
    p.add_argument("--retrain-trn", type=int, default=3000,
                   help="Retrain TRN symbols (default: 3000)")
    p.add_argument("--timeline", action="store_true",
                   help="Print signal timeline after generation")
    args = p.parse_args()

    cfg = HandshakeConfig(
        sample_rate=args.sample_rate,
        line_delay_ms=args.line_delay,
        num_retrains=args.retrains,
        retrain_type=args.retrain_type,
        data_duration_s=args.data_duration,
        time_before_retrain_s=args.retrain_interval,
        num_rings=args.rings,
        dial_digits=args.digits,
        trn_symbols_ans=args.trn_ans,
        trn_symbols_call=args.trn_call,
        retrain_trn_symbols=args.retrain_trn,
    )

    sim = HandshakeSimulator(cfg)
    sim.save_wav(args.output)
    if args.timeline:
        sim.print_timeline()


if __name__ == "__main__":
    main()

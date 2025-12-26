"""
V.34 Modem Handshake Audio Generator

Generates authentic V.34 modem handshake audio based on ITU-T specifications.
Produces a stereo WAV file with call modem on left channel and answer modem on right.

Based on ITU-T V.34, V.8, and V.21 specifications.
"""

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d


class V34Scrambler:
    """V.34 G(x) Scrambler implementation based on ITU-T specifications."""
    
    def __init__(self, mode='call'):
        self.shift_register = np.zeros(24, dtype=int)
        self.mode = mode

    def process_bit(self, input_bit):
        index_one, index_two = (17, 22) if self.mode == 'call' else (4, 22)
        output_bit = int(input_bit) ^ self.shift_register[index_one] ^ self.shift_register[index_two]
        self.shift_register = np.roll(self.shift_register, 1)
        self.shift_register[0] = output_bit
        return output_bit


class V34Generator:
    """Generates complete V.34 modem handshake audio sequences."""
    
    # Probing phase frequencies with their phase offsets
    PROBING_PHASES = {
        150: 0, 300: 180, 450: 0, 600: 0, 750: 0, 1050: 0, 1350: 0,
        1500: 0, 1650: 180, 1950: 0, 2100: 0, 2250: 180, 2550: 0,
        2700: 180, 2850: 0, 3000: 180, 3150: 180, 3300: 180, 3450: 180,
        3600: 0, 3750: 0
    }
    
    def __init__(self, sampling_rate=44100):
        self.sampling_rate = sampling_rate
        self.symbols_per_second = 3000
        self.symbol_period = 1.0 / self.symbols_per_second
        self.v21_baud_rate = 300
        self.info_baud_rate = 600

        # V.34 carrier frequencies
        self.carrier_frequency_calling = 1829
        self.carrier_frequency_answering = 1920
        
        # V.21 FSK frequencies
        self.v21_low_mark = 1180
        self.v21_low_space = 1080
        self.v21_high_mark = 1850
        self.v21_high_space = 1650
        
        # Info sequence frequencies
        self.frequency_answer_info = 2400  # Tone A
        self.frequency_call_info = 1200    # Tone B
        self.frequency_guard_tone = 1800

    # --- Utility Methods ---
    
    def _get_rrc_filter(self, samples_per_symbol, span=8, alpha=0.75):
        """Creates Root-Raised Cosine filter coefficients."""
        t = np.arange(-span * samples_per_symbol / 2, span * samples_per_symbol / 2 + 1) / samples_per_symbol
        h = np.zeros_like(t)
        for i, ti in enumerate(t):
            if ti == 0:
                h[i] = 1 - alpha + 4 * alpha / np.pi
            elif alpha != 0 and abs(ti) == 1 / (4 * alpha):
                h[i] = (alpha / np.sqrt(2)) * (
                    ((1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))) +
                    ((1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha)))
                )
            else:
                num = np.sin(np.pi * ti * (1 - alpha)) + 4 * alpha * ti * np.cos(np.pi * ti * (1 + alpha))
                den = np.pi * ti * (1 - (4 * alpha * ti)**2)
                h[i] = num / den
        return h / np.sqrt(np.sum(h**2))

    def _to_stereo(self, mono_signal, side='both'):
        """Convert mono signal to stereo with specified channel placement."""
        output = np.zeros((len(mono_signal), 2))
        if side in ['left', 'call']:
            output[:, 0] = mono_signal
        elif side in ['right', 'ans']:
            output[:, 1] = mono_signal
        else:
            output[:, 0] = mono_signal
            output[:, 1] = mono_signal
        return output

    def _silence(self, duration):
        """Generate mono silence of specified duration."""
        return np.zeros(int(duration * self.sampling_rate))

    def _stereo_silence(self, duration):
        """Generate stereo silence of specified duration."""
        return self._to_stereo(self._silence(duration))

    def _apply_fade(self, signal, fade_ms=2.0):
        """Apply linear fade-in and fade-out to signal edges."""
        fade_samples = int(self.sampling_rate * fade_ms / 1000.0)
        if fade_samples <= 1:
            return signal
        ramp = np.linspace(0, 1, fade_samples)
        signal[:fade_samples] *= ramp
        signal[-fade_samples:] *= ramp[::-1]
        return signal

    # --- Modulation Components ---

    def _generate_ansam(self, duration=2.0):
        """Generate ANSam tone with phase reversals and AM modulation."""
        t = np.arange(int(duration * self.sampling_rate)) / self.sampling_rate
        carrier = np.cos(2 * np.pi * 2100 * t)
        
        # Phase reversals every 450ms using smooth tanh transition
        rev_oscillator = np.sin(2 * np.pi * (1 / 0.9) * t)
        reversals = np.tanh(100 * rev_oscillator)
        
        # 15Hz AM modulation
        am = 1 + 0.2 * np.sin(2 * np.pi * 15 * t)
        
        signal = 0.5 * carrier * reversals * am
        return self._apply_fade(signal, fade_ms=25.0)

    def _generate_v21_gfsk(self, bit_sequence, channel='LOW', initial_phase=0):
        """Generate V.21 signal using Gaussian Frequency Shift Keying."""
        if channel == 'LOW':
            f_mark, f_space = self.v21_low_mark, self.v21_low_space
        else:
            f_mark, f_space = self.v21_high_mark, self.v21_high_space
            
        center_freq = (f_mark + f_space) / 2.0
        deviation = (f_mark - f_space) / 2.0
        samples_per_bit = int(self.sampling_rate / self.v21_baud_rate)
        
        # Create NRZ frequency profile
        bit_values = np.array([1.0 if b == '1' else -1.0 for b in bit_sequence])
        freq_trajectory = np.repeat(bit_values, samples_per_bit)
        
        # Gaussian smoothing for GFSK
        sigma = 0.5 * samples_per_bit
        smooth_freq = gaussian_filter1d(freq_trajectory, sigma=sigma)
        
        # Convert to instantaneous frequencies and integrate for phase
        instant_freq = center_freq + (smooth_freq * deviation)
        delta_phases = 2 * np.pi * instant_freq / self.sampling_rate
        phases = np.cumsum(delta_phases) + initial_phase
        
        audio = 0.3 * np.sin(phases)
        final_phase = phases[-1] % (2 * np.pi)
        
        return self._apply_fade(audio, fade_ms=5.0), final_phase

    def _generate_v34_info_dpsk(self, bit_sequence, carrier_freq, volume=0.25, 
                                 add_guard=False, initial_phase=0):
        """Generate V.34 INFO sequence using DPSK modulation with RRC filtering."""
        samples_per_bit = int(self.sampling_rate / self.info_baud_rate)
        
        # Differential encoding
        symbols = []
        current_state = 1.0
        for bit in bit_sequence:
            if bit == '1':
                current_state *= -1.0
            symbols.append(current_state)
            
        # Upsample and apply RRC filter
        upsampled = np.zeros(len(symbols) * samples_per_bit)
        upsampled[::samples_per_bit] = symbols
        
        rrc_kernel = self._get_rrc_filter(samples_per_bit, span=10, alpha=0.75)
        envelope = np.convolve(upsampled, rrc_kernel, mode='same')
        
        t = np.arange(len(envelope)) / self.sampling_rate
        modulated = envelope * np.cos(2 * np.pi * carrier_freq * t + initial_phase) * volume
        
        if add_guard:
            modulated += (volume * 0.45) * np.cos(2 * np.pi * self.frequency_guard_tone * t)
            
        duration = len(envelope) / self.sampling_rate
        new_phase = (initial_phase + 2 * np.pi * carrier_freq * duration) % (2 * np.pi)
        return modulated, new_phase

    def _generate_tone(self, frequency, dur1, dur2=0, initial_phase=0.0,
                        volume=0.3, guard_freq=0.0, guard_phase=0.0,
                        transition_ms=1.5):
        """
        Generate tone with optional 180° phase reversal.
        
        If dur2=0, generates continuous tone of length dur1.
        If dur2>0, generates tone with phase reversal at dur1/dur2 boundary.
        """
        n1 = int(round(dur1 * self.sampling_rate))
        n2 = int(round(dur2 * self.sampling_rate))
        n = n1 + n2

        t = np.arange(n) / self.sampling_rate
        carrier = volume * np.cos(2 * np.pi * frequency * t + initial_phase)

        has_reversal = n2 > 0
        if has_reversal:
            # Envelope with half-cosine transition from +1 to -1
            envelope = np.ones(n, dtype=np.float64)
            trans = max(2, min(int(round((transition_ms / 1000.0) * self.sampling_rate)), n))
            
            start = max(0, n1 - trans // 2)
            end = min(n, start + trans)
            
            envelope[start:end] = np.cos(np.linspace(0.0, np.pi, end - start, endpoint=False))
            envelope[end:] = -1.0
            signal = carrier * envelope
        else:
            signal = carrier

        new_guard_phase = guard_phase
        if guard_freq > 0:
            signal += volume * np.cos(2 * np.pi * guard_freq * t + guard_phase)
            new_guard_phase = (guard_phase + 2 * np.pi * guard_freq * (n / self.sampling_rate)) % (2 * np.pi)

        phase_next = (initial_phase + 2 * np.pi * frequency * (n / self.sampling_rate)) % (2 * np.pi)
        if has_reversal:
            phase_next = (phase_next + np.pi) % (2 * np.pi)

        return signal, phase_next, new_guard_phase

    def _generate_v34_qam_sequence(self, bit_stream, fc, mode, zn_start=0, volume=0.3):
        """Generate V.34 QAM modulated sequence with scrambling."""
        scrambler = V34Scrambler(mode)
        symbols_bits = [bit_stream[i:i+2] for i in range(0, len(bit_stream), 2)]
        num_symbols = len(symbols_bits)
        samples_per_symbol = int(self.sampling_rate / self.symbols_per_second)
        
        upsampled_i = np.zeros(num_symbols * samples_per_symbol)
        upsampled_q = np.zeros(num_symbols * samples_per_symbol)
        
        zn = zn_start
        for n, bits in enumerate(symbols_bits):
            i1n = scrambler.process_bit(int(bits[0]))
            i2n = scrambler.process_bit(int(bits[1]))
            zn = (2 * i2n + i1n + zn) % 4
            phase = (np.pi / 4.0) - (zn * np.pi / 2.0)
            upsampled_i[n * samples_per_symbol] = np.cos(phase)
            upsampled_q[n * samples_per_symbol] = np.sin(phase)

        # RRC pulse shaping
        rrc_kernel = self._get_rrc_filter(samples_per_symbol, span=16, alpha=0.25)
        smooth_i = np.convolve(upsampled_i, rrc_kernel, mode='same')
        smooth_q = np.convolve(upsampled_q, rrc_kernel, mode='same')
        
        t = np.arange(len(smooth_i)) / self.sampling_rate
        audio = (smooth_i * np.cos(2 * np.pi * fc * t) - 
                 smooth_q * np.sin(2 * np.pi * fc * t)) * volume
                 
        return audio, zn

    # --- Phase Implementations ---

    def _dialtone_phase(self, duration=1.5, freq=425.0, level=0.35, side="ans"):
        """Generate dial tone."""
        t = np.arange(int(duration * self.sampling_rate)) / self.sampling_rate
        tone = level * np.sin(2 * np.pi * freq * t)
        return self._to_stereo(self._apply_fade(tone), side)

    def _ringback_phase(self, duration=3, freq=425.0, on_time=1.0, off_time=4.0,
                        level=0.40, harmonic2_rel=0.12, side="ans"):
        """Generate ringback tone with optional 2nd harmonic."""
        t = np.arange(int(on_time * self.sampling_rate)) / self.sampling_rate
        burst = np.sin(2 * np.pi * freq * t) + harmonic2_rel * np.sin(4 * np.pi * freq * t)
        burst = self._apply_fade(burst / np.max(np.abs(burst)) * level, fade_ms=20)
        
        cycle = np.concatenate([burst, self._silence(off_time)])
        sig = np.tile(cycle, int(np.ceil(duration * self.sampling_rate / len(cycle))))
        return self._to_stereo(self._apply_fade(sig[:int(duration * self.sampling_rate)], fade_ms=20), side)

    def _dtmf_phase(self, digits="84959622403"):
        """Generate DTMF dialing sequence."""
        DTMF_TABLE = {
            "1": (697, 1209), "2": (697, 1336), "3": (697, 1477),
            "4": (770, 1209), "5": (770, 1336), "6": (770, 1477),
            "7": (852, 1209), "8": (852, 1336), "9": (852, 1477),
            "0": (941, 1336)
        }
        
        DT_FREQ, DT_LEVEL, DT_PRE = 425.0, 0.35, 0.5
        DTMF_DUR, DTMF_PAUSE = 0.15, 0.05

        def gen_dtmf(digit):
            t = np.arange(int(DTMF_DUR * self.sampling_rate)) / self.sampling_rate
            f1, f2 = DTMF_TABLE[digit]
            tone = 0.5 * (np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t))
            return self._to_stereo(self._apply_fade(tone), 'call')

        # Pre-dial tone + first digit with overlapping dial tone
        pre_dial = self._dialtone_phase(duration=DT_PRE, freq=DT_FREQ, level=DT_LEVEL, side="ans")
        first_mix = gen_dtmf(digits[0]) + self._dialtone_phase(duration=DTMF_DUR, freq=DT_FREQ, level=DT_LEVEL, side="ans")

        segments = [pre_dial, first_mix]
        silence = self._to_stereo(self._silence(DTMF_PAUSE), 'call')

        for digit in digits[1:]:
            segments.extend([silence, gen_dtmf(digit)])

        return np.concatenate(segments)

    def _v8bis_phase(self):
        """Phase 1 Part A: V.8bis Capabilities Exchange."""
        def gen_bis(dual, single, d1=0.4, d2=0.1):
            t1 = np.arange(int(d1 * self.sampling_rate)) / self.sampling_rate
            seg1 = sum(0.3 * np.sin(2 * np.pi * f * t1) for f in dual)
            t2 = np.arange(int(d2 * self.sampling_rate)) / self.sampling_rate
            seg2 = 0.4 * np.sin(2 * np.pi * single * t2)
            return np.concatenate([self._apply_fade(seg1), self._apply_fade(seg2)])

        def tone(freq, dur, amp):
            t = np.arange(int(dur * self.sampling_rate)) / self.sampling_rate
            return amp * np.sin(2 * np.pi * freq * t)

        gap = self._stereo_silence(0.05)
        
        # CRe (Answerer) and CRd (Caller)
        cre = self._to_stereo(gen_bis((1375, 2002), 400), 'ans')
        esr = self._to_stereo(tone(1650, 0.1, 0.4), 'call')
        crd = self._to_stereo(gen_bis((1529, 2225), 1900), 'call')

        # V.8bis messages
        hdlc_flag = "01111110"
        cl_bits = "0111111001001000100100110000000100000001000000011001000011111110"
        ms_bits = "0111111010001000100000010000000100000001000000011000000101111110"
        
        cl_fsk, _ = self._generate_v21_gfsk(cl_bits, 'LOW')
        ms_fsk, _ = self._generate_v21_gfsk(ms_bits, 'HIGH')
        ack_fsk, _ = self._generate_v21_gfsk(hdlc_flag + "00001111" + hdlc_flag, 'LOW')

        return [cre, crd, esr, 
                self._to_stereo(cl_fsk, 'call'), gap,
                self._to_stereo(ms_fsk, 'ans'),
                self._to_stereo(ack_fsk, 'call')]

    def _encode_v8_frame(self, data_bits, is_cm_or_jm=True):
        """Wrap data in V.8 frame format per Table 1/V.8."""
        preamble = "1" * 10
        sync = "0000001111" if is_cm_or_jm else "0000000001"
        return preamble + sync + data_bits

    def _generate_v21_repetitive(self, frame_bits, num_repeats, channel='LOW'):
        """Generate repetitive V.21 FSK signal."""
        full_bits = frame_bits * num_repeats
        audio, _ = self._generate_v21_gfsk(full_bits, channel=channel)
        return audio

    def _v8_phase(self):
        """V.8 Menu Exchange phase."""
        cm_payload = ("0100000111" "0101001101" "0110010001" 
                      "0001010011" "0010101001" "0101100001" "0111001001")
        jm_payload = ("0100000111" "0101001101" "0110010001"
                      "0000010011" "0111000101" "0101100001" "0101001001")
        cj_payload = "0000000001"
        
        cm_frame = self._encode_v8_frame(cm_payload)
        jm_frame = self._encode_v8_frame(jm_payload)
        
        # Call side: Silence -> CM (repeated) -> CJ
        pre_cm_delay = 2.45
        call_silence = self._silence(pre_cm_delay)
        cm_signal = self._apply_fade(self._generate_v21_repetitive(cm_frame, 6, 'LOW'))
        cj_signal = self._apply_fade(self._generate_v21_repetitive(cj_payload, 6, 'LOW'))
        call_mono = np.concatenate([call_silence, cm_signal, cj_signal])

        # Answer side: ANSam -> pause -> JM (repeated)
        ansam_duration = pre_cm_delay + 0.8
        ansam_signal = self._generate_ansam(duration=ansam_duration)
        transition_silence = self._silence(0.1)
        jm_signal = self._generate_v21_repetitive(jm_frame, 4, 'HIGH')
        ans_mono = np.concatenate([ansam_signal, transition_silence, jm_signal])

        # Build duplex block
        total_len = max(len(call_mono), len(ans_mono))
        duplex = np.zeros((total_len, 2))
        duplex[:len(call_mono), 0] = call_mono
        duplex[:len(ans_mono), 1] = ans_mono

        return [duplex]

    def _v34_probing_ranging_phase(self):
        """Phase 2: Probing and Ranging (INFO sequences, L1/L2, Tones A/B)."""
        # INFO sequence bit patterns
        info0c_bits = "111101110010111111111000101000101110110001111011"
        info0a_bits = "111101110010101111111000010001000111110110011111"
        info1c_bits = "0111101110010000110000000001100011000010111000010111000010111000010000101010100100100000000011001010100010000111"
        info1a_bits = "11110111001010000000000000000000000111100100001011000000000000010011011000011011111"

        L1_LEN, L2_LEN = 0.16, 0.4

        def gen_probing(l1=True):
            """Generate L1 or L2 probing signal."""
            dur = L1_LEN if l1 else L2_LEN
            t = np.arange(int(dur * self.sampling_rate)) / self.sampling_rate
            sig = np.zeros_like(t)
            tones = [f for f in range(150, 3900, 150) if f not in [900, 1200, 1800, 2400]]
            for f in tones:
                p_rad = np.radians(self.PROBING_PHASES.get(f, 0))
                sig += np.cos(2 * np.pi * f * t + p_rad)
            return self._apply_fade((sig / len(tones)) * (3.0 if l1 else 1.0), fade_ms=20)

        # Generate INFO sequences with phase continuity
        i0c, ph_c = self._generate_v34_info_dpsk(info0c_bits, self.frequency_call_info)
        i0a, ph_a = self._generate_v34_info_dpsk(info0a_bits, self.frequency_answer_info, add_guard=True)
        
        # Tone B with reversal
        tone_b, ph_c, _ = self._generate_tone(self.frequency_call_info, 0.1, 0.01, ph_c)
        tone_b = self._apply_fade(tone_b, fade_ms=5.0)

        # Tone A with reversal
        tone_a, ph_a, _ = self._generate_tone(
            self.frequency_answer_info, 0.05, 0.1, ph_a,
            volume=0.22, guard_freq=self.frequency_guard_tone
        )
        tone_a = self._apply_fade(tone_a, fade_ms=5.0)

        # Probing signals
        l1, l2 = gen_probing(True), gen_probing(False)

        # INFO1 sequences
        i1c, _ = self._generate_v34_info_dpsk(info1c_bits, self.frequency_call_info, initial_phase=ph_c)
        i1c = self._apply_fade(i1c)

        tone_a10, ph_a, _ = self._generate_tone(
            self.frequency_answer_info, 0.01, initial_phase=ph_a,
            volume=0.22, guard_freq=self.frequency_guard_tone
        )
        
        tone_a2_rev, ph_a2, _ = self._generate_tone(
            self.frequency_answer_info, 0.05, 0.01, ph_a,
            volume=0.22, guard_freq=self.frequency_guard_tone
        )
        tone_a2_rev = self._apply_fade(tone_a2_rev, fade_ms=5.0)

        tone_a2, ph_a, _ = self._generate_tone(
            self.frequency_answer_info, 0.25, initial_phase=ph_a,
            volume=0.22, guard_freq=self.frequency_guard_tone
        )
        
        i1a, _ = self._generate_v34_info_dpsk(
            info1a_bits, self.frequency_answer_info, 
            add_guard=True, initial_phase=ph_a
        )
        i1a = self._apply_fade(i1a)

        # Build stereo channels
        left = np.concatenate([
            self._silence(0.07), i0c, tone_b,
            self._silence(L1_LEN + L2_LEN + 0.02),
            tone_b, l1, l2, i1c
        ])
        right = np.concatenate([
            self._silence(0.075), i0a, tone_a, tone_a10,
            l1, l2, tone_a2_rev,
            self._silence(L1_LEN + L2_LEN),
            self._apply_fade(tone_a2, fade_ms=5.0), i1a
        ])
        
        stereo = np.zeros((max(len(left), len(right)), 2))
        stereo[:len(left), 0] = left
        stereo[:len(right), 1] = right
        return stereo

    def _v34_training_phase(self):
        """Phase 3: Training per Figure 19/V.34."""
        T = self.symbol_period
        j_pattern = [0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1]
        jb_pattern = [1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1]

        def gen_preamble(fc, mode):
            """Generate S -> S-bar -> MD -> S -> S-bar -> PP sequence."""
            phase = np.pi / 4
            guard_phase = 0.0

            s1, phase, guard_phase = self._generate_tone(fc, 128*T, 16*T, initial_phase=phase)
            md, phase, guard_phase = self._generate_tone(fc, 32*T, initial_phase=phase)
            s2, phase, guard_phase = self._generate_tone(fc, 128*T, 16*T, initial_phase=phase)
            pp, phase, guard_phase = self._generate_tone(fc, 48*T, initial_phase=phase)

            return np.concatenate([s1, md, s2, pp])

        # Answerer starts first
        ans_preamble = gen_preamble(self.carrier_frequency_answering, 'ans')
        ans_trn, zn = self._generate_v34_qam_sequence([1]*10000, self.carrier_frequency_answering, 'ans')
        ans_j, _ = self._generate_v34_qam_sequence(j_pattern * 8, self.carrier_frequency_answering, 'ans', zn_start=zn)
        
        full_ans_block = np.concatenate([self._silence(0.07), ans_preamble, ans_trn, ans_j])

        # Caller waits, then transmits
        call_wait = self._silence(len(full_ans_block) / self.sampling_rate)
        call_preamble = gen_preamble(self.carrier_frequency_calling, 'call')
        call_trn, zn = self._generate_v34_qam_sequence([1]*14000, self.carrier_frequency_calling, 'call')
        call_j, zn = self._generate_v34_qam_sequence(j_pattern * 8, self.carrier_frequency_calling, 'call', zn_start=zn)
        call_j_prime, zn = self._generate_v34_qam_sequence(jb_pattern * 3, self.carrier_frequency_calling, 'call', zn_start=zn)
        call_final_trn, _ = self._generate_v34_qam_sequence([1]*15000, self.carrier_frequency_answering, 'call', zn_start=zn)
        
        full_call_block = np.concatenate([call_wait, call_preamble, call_trn, call_j, call_j_prime, call_final_trn])

        # Answerer final response
        ans_wait = self._silence((len(full_call_block) - len(call_final_trn)) / self.sampling_rate - len(full_ans_block) / self.sampling_rate)
        ans_final_trn, _ = self._generate_v34_qam_sequence([1]*15000, self.carrier_frequency_answering, 'ans')
        
        ans_total = np.concatenate([full_ans_block, ans_wait, ans_final_trn])
        call_total = full_call_block

        max_len = max(len(ans_total), len(call_total))
        stereo = np.zeros((max_len, 2))
        stereo[:len(call_total), 0] = call_total * 0.7
        stereo[:len(ans_total), 1] = ans_total * 0.7
        
        return stereo

    def generate_complete_handshake(self, filename):
        """Generate complete V.34 modem handshake and save to WAV file."""
        print("Generating V.34 modem handshake...")
        
        sequence = [
            self._dtmf_phase(),
            self._stereo_silence(1.5),
            self._ringback_phase(),
            self._stereo_silence(0.5),
            *self._v8_phase(),
            self._v34_probing_ranging_phase(),
            self._v34_training_phase(),
            self._stereo_silence(1.0),
        ]

        final_audio = np.concatenate(sequence)
        final_audio = (final_audio / np.max(np.abs(final_audio)) * 32767).astype(np.int16)
        wavfile.write(filename, self.sampling_rate, final_audio)
        print(f"Saved to '{filename}'")


if __name__ == "__main__":
    generator = V34Generator()
    generator.generate_complete_handshake("v34_modem_handshake.wav")

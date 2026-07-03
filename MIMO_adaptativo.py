import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.gridspec as gridspec
from PIL import Image
import os
import gc
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import tkinter.font as tkfont

# ─────────────────────────────────────────────
#  TABLAS LTE Y CONFIGURACIONES
# ─────────────────────────────────────────────
BW_TABLE = {
    1.4: {"subcarriers_max": 93.3,  "useful_bw_mhz": 1.08, "data_subcarriers": 72,   "fft_size": 128},
    3.0: {"subcarriers_max": 200,   "useful_bw_mhz": 2.70, "data_subcarriers": 180,  "fft_size": 256},
    5.0: {"subcarriers_max": 333.3, "useful_bw_mhz": 4.50, "data_subcarriers": 300,  "fft_size": 512},
   10.0: {"subcarriers_max": 666.6, "useful_bw_mhz": 9.00, "data_subcarriers": 600,  "fft_size": 1024},
   15.0: {"subcarriers_max": 1000,  "useful_bw_mhz": 13.5, "data_subcarriers": 900,  "fft_size": 1024},
   20.0: {"subcarriers_max": 1333.3,"useful_bw_mhz": 18.0, "data_subcarriers": 1200, "fft_size": 2048},
}

CP_TYPES = {
    "normal":    4.7e-6,
    "extendido": 16.6e-6,
}

BITS_PER_SYMBOL = {"QPSK": 2, "16QAM": 4, "64QAM": 6}

MC_ITERATIONS = 3
MC_BW_MHZ = 20.0
MC_CP_TYPE = "normal"

# Espaciado de pilotos
PILOT_SPACING = 6

def fft_idx_to_freq_khz(idx, fft_size):
    idx = np.asarray(idx)
    freq = np.where(idx <= fft_size // 2, idx * 15.0, (idx - fft_size) * 15.0)
    return freq

def make_constellation(mod):
    if mod == "QPSK":
        return np.array([1+1j, -1+1j, -1-1j, 1-1j]) / np.sqrt(2)
    elif mod == "16QAM":
        vals = [-3, -1, 1, 3]
        pts = np.array([x + 1j*y for y in vals[::-1] for x in vals]) / np.sqrt(10)
        gray_order = [0,1,3,2, 4,5,7,6, 12,13,15,14, 8,9,11,10]
        return pts[gray_order]
    elif mod == "64QAM":
        vals = [-7,-5,-3,-1,1,3,5,7]
        return np.array([x + 1j*y for y in vals[::-1] for x in vals]) / np.sqrt(42)
    raise ValueError(f"Modulación desconocida: {mod}")

def bits_to_symbols(bits, constellation, bps):
    pad = (-len(bits)) % bps
    bits_padded = np.concatenate([bits, np.zeros(pad, dtype=int)])
    indices = bits_padded.reshape(-1, bps).dot(1 << np.arange(bps-1, -1, -1))
    return constellation[indices], pad

def symbols_to_bits(symbols, constellation, bps):
    dists = np.abs(symbols[:, None] - constellation[None, :])
    indices = np.argmin(dists, axis=1)
    bits_matrix = ((indices[:, None] & (1 << np.arange(bps-1, -1, -1))) > 0).astype(int)
    return bits_matrix.flatten()

# ─────────────────────────────────────────────
#  MAPEO/DEMAPEO PARA DOS ANTENAS CON MODULACIÓN
#  DISTINTA (PARC — Per-Antenna Rate Control)
#
#  Cada "slot" (una subportadora de datos, en un instante
#  de símbolo OFDM) transporta bps1 bits para TX1 seguidos
#  de bps2 bits para TX2. Así ambos flujos quedan con la
#  MISMA cantidad de símbolos (uno por antena por slot),
#  que es lo que necesita el modulador/receptor MIMO,
#  aunque cada símbolo cargue una cantidad distinta de bits.
# ─────────────────────────────────────────────
def bits_to_symbols_dual(bits, const1, bps1, const2, bps2):
    total = bps1 + bps2
    pad = (-len(bits)) % total
    bits_padded = np.concatenate([bits, np.zeros(pad, dtype=int)])
    pairs = bits_padded.reshape(-1, total)
    bits1 = pairs[:, :bps1]
    bits2 = pairs[:, bps1:]
    idx1 = bits1.dot(1 << np.arange(bps1-1, -1, -1))
    idx2 = bits2.dot(1 << np.arange(bps2-1, -1, -1))
    return const1[idx1], const2[idx2], pad

def symbols_to_bits_dual(sym1, sym2, const1, bps1, const2, bps2):
    bits1 = symbols_to_bits(sym1, const1, bps1).reshape(-1, bps1)
    bits2 = symbols_to_bits(sym2, const2, bps2).reshape(-1, bps2)
    return np.concatenate([bits1, bits2], axis=1).reshape(-1)

# ─────────────────────────────────────────────
#  CANAL MULTIPATH PARA MIMO (N_TX x N_RX)
# ─────────────────────────────────────────────
def crear_canales(n_antenas):
    canales = []
    for _ in range(n_antenas):
        h = np.array([
            1.0 + 0j,
            np.random.uniform(0.0, 0.5) * np.exp(1j*np.random.uniform(0, 2*np.pi)),
            np.random.uniform(0.0, 0.3) * np.exp(1j*np.random.uniform(0, 2*np.pi)),
        ])
        h /= np.sqrt(np.sum(np.abs(h)**2))
        canales.append(h)
    return canales

def make_mimo_channels(fft_size, n_tx, n_rx):
    H_channels = [[None]*n_tx for _ in range(n_rx)]
    h_channels = [[None]*n_tx for _ in range(n_rx)]
    canales = crear_canales(n_tx * n_rx)
    k = 0
    for r in range(n_rx):
        for t in range(n_tx):
            h = canales[k]; k += 1
            H = np.fft.fft(h, fft_size)
            H_channels[r][t] = H
            h_channels[r][t] = h
    return H_channels, h_channels

# ─────────────────────────────────────────────
#  SISTEMA OFDM (SISO O MIMO 2x2 + SIC)
#  Con estimación de canal basada en PILOTOS reales
#  y soporte de modulación distinta por antena (PARC)
# ─────────────────────────────────────────────
class MIMO_SIC_OFDMSystem:
    def __init__(self, bw_mhz, mod, cp_type, mode="MIMO 2x2 + SIC",
                 snr_db=20, pilot_spacing=PILOT_SPACING, mod_tx2=None):
        """
        mod      : modulación de TX1 (o única, si mod_tx2 es None → misma
                   modulación en ambas antenas, comportamiento original).
        mod_tx2  : modulación de TX2. Si es None, se usa `mod` (simétrico).
                   Si difiere de `mod`, se activa el esquema PARC
                   (Per-Antenna Rate Control): cada antena mapea/demapea
                   con su propia constelación.
        """
        self.bw_mhz       = bw_mhz
        self.mod          = mod          # alias de modulación TX1 (o única)
        self.mod_tx2      = mod_tx2 if mod_tx2 is not None else mod
        self.cp_type      = cp_type
        self.mode         = mode
        self.snr_db       = snr_db
        self.pilot_spacing = pilot_spacing

        self.n_tx = 1 if mode == "SISO" else 2
        self.n_rx = 1 if mode == "SISO" else 2

        info = BW_TABLE[bw_mhz]
        self.fft_size   = info["fft_size"]
        self.n_data_sc  = info["data_subcarriers"]

        # ── Modulación por antena ──
        self.mod_tx1  = mod
        self.bps1     = BITS_PER_SYMBOL[self.mod_tx1]
        self.bps2     = BITS_PER_SYMBOL[self.mod_tx2]
        self.constellation1 = make_constellation(self.mod_tx1)
        self.constellation2 = make_constellation(self.mod_tx2)

        # Alias de compatibilidad (usados en modo SISO)
        self.bps            = self.bps1
        self.constellation  = self.constellation1

        self.Fs     = self.fft_size * 15e3
        self.cp_len = int(np.round(CP_TYPES[cp_type] * self.Fs))

        # ── Subportadoras activas (simetría LTE) ──
        half = self.n_data_sc // 2
        sc_all = list(range(1, half+1)) + list(range(self.fft_size - half, self.fft_size))
        self.sc_all      = np.array(sc_all)                        
        self.sc_freqs_all = fft_idx_to_freq_khz(self.sc_all, self.fft_size)

        # ── Separar PILOTOS y DATOS (igual que SIMO) ──
        pilot_idx_local  = np.arange(0, self.n_data_sc, pilot_spacing)
        data_idx_local   = np.array([i for i in range(self.n_data_sc)
                                      if i not in set(pilot_idx_local)])

        self.pilot_sc        = self.sc_all[pilot_idx_local]
        self.pilot_freqs_khz = self.sc_freqs_all[pilot_idx_local]
        self.data_sc         = self.sc_all[data_idx_local]
        self.data_freqs_khz  = self.sc_freqs_all[data_idx_local]

        self.n_pilots        = len(self.pilot_sc)
        self.n_data_per_sym  = len(self.data_sc)

        # Índices de ordenamiento para interpolación
        self._pilot_sort         = np.argsort(self.pilot_freqs_khz)
        self._data_sort          = np.argsort(self.data_freqs_khz)
        self._data_unsort        = np.argsort(self._data_sort)
        self._pilot_freqs_sorted = self.pilot_freqs_khz[self._pilot_sort]
        self._data_freqs_sorted  = self.data_freqs_khz[self._data_sort]

        self.H_real_channels, self.h_channels = make_mimo_channels(
            self.fft_size, self.n_tx, self.n_rx)

        # Se llenará tras transmitir 
        self.H_estimated = None   # shape: [n_rx][n_tx] → array (n_data_per_sym,)

    # ── Modulación SISO: pilotos fijos ──
    def modulate_batch(self, data_syms_batch, pilot_value=1.0+0j):
        n_sym  = data_syms_batch.shape[0]
        frames = np.zeros((n_sym, self.fft_size), dtype=complex)
        frames[:, self.pilot_sc] = pilot_value
        frames[:, self.data_sc]  = data_syms_batch
        time_sigs = np.fft.ifft(frames, axis=-1) * np.sqrt(self.fft_size)
        cp = time_sigs[:, -self.cp_len:]
        return np.concatenate([cp, time_sigs], axis=1)

    # ── Modulación MIMO: pilotos ortogonales alternados por símbolo ──
    #
    #   Símbolo par   → TX1 envía piloto=1, TX2 envía piloto=0
    #   Símbolo impar → TX1 envía piloto=0, TX2 envía piloto=1
    #
    #   Así el receptor puede aislar cada canal individualmente:
    #     H[r][0] ← usando solo símbolos pares:   Y_r[piloto] / 1
    #     H[r][1] ← usando solo símbolos impares: Y_r[piloto] / 1
    def modulate_batch_mimo(self, data_syms_tx1, data_syms_tx2):
        n_sym = data_syms_tx1.shape[0]
        tx1   = np.zeros((n_sym, self.fft_size), dtype=complex)
        tx2   = np.zeros((n_sym, self.fft_size), dtype=complex)

        even = np.arange(0, n_sym, 2)   # símbolos pares
        odd  = np.arange(1, n_sym, 2)   # símbolos impares

        # np.ix_ garantiza indexación cruzada correcta (filas × columnas)
        tx1[np.ix_(even, self.pilot_sc)] = 1.0 + 0j   # TX1 activo en pares
        tx2[np.ix_(even, self.pilot_sc)] = 0.0 + 0j   # TX2 silencio en pares
        if len(odd) > 0:
            tx1[np.ix_(odd, self.pilot_sc)] = 0.0 + 0j   # TX1 silencio en impares
            tx2[np.ix_(odd, self.pilot_sc)] = 1.0 + 0j   # TX2 activo en impares

        tx1[:, self.data_sc] = data_syms_tx1
        tx2[:, self.data_sc] = data_syms_tx2

        def to_time(f):
            t = np.fft.ifft(f, axis=-1) * np.sqrt(self.fft_size)
            cp = t[:, -self.cp_len:]
            return np.concatenate([cp, t], axis=1)

        return to_time(tx1), to_time(tx2)

    # ── Estimación LS + interpolación lineal (SISO / una sola fuente TX) ──
    def _estimate_channel_pilots(self, Y_freq, sym_mask=None, pilot_value=1.0+0j):
        """
        Y_freq   : (n_sym, fft_size)
        sym_mask : índices de los símbolos donde el piloto conocido vale pilot_value.
                   Si es None se usan todos los símbolos.
        Devuelve H_est (n_data_per_sym,) promediado sobre sym_mask.
        """
        Y_use = Y_freq[sym_mask] if sym_mask is not None else Y_freq

        # 1. LS en posiciones piloto
        H_pilots = Y_use[:, self.pilot_sc] / pilot_value       # (n_use, n_pilots)

        # 2. Ordenar por frecuencia
        H_ps = H_pilots[:, self._pilot_sort]

        xp = self._pilot_freqs_sorted
        xi = self._data_freqs_sorted

        # 3. Interpolación lineal
        idx = np.searchsorted(xp, xi, side='right') - 1
        idx = np.clip(idx, 0, len(xp) - 2)
        x0  = xp[idx];   x1 = xp[idx + 1]
        t   = (xi - x0) / (x1 - x0 + 1e-30)

        H_est_sorted = ((H_ps[:, idx].real + t*(H_ps[:, idx+1].real - H_ps[:, idx].real)) +
                     1j*(H_ps[:, idx].imag + t*(H_ps[:, idx+1].imag - H_ps[:, idx].imag)))

        # 4. Deshacer ordenamiento y promediar en tiempo
        return np.mean(H_est_sorted[:, self._data_unsort], axis=0)   # (n_data_per_sym,)

    def transmit_bits(self, bits, lite_mode=False):
        snr_lin = 10 ** (self.snr_db / 10)
        sigma2  = 1.0 / snr_lin
        pilot_value = 1.0 + 0j

        # ════════════════════════════════════════
        #  SISO
        # ════════════════════════════════════════
        if self.mode == "SISO":
            syms_data, pad = bits_to_symbols(bits, self.constellation1, self.bps1)

            n_sym      = int(np.ceil(len(syms_data) / self.n_data_per_sym))
            n_pad_sym  = n_sym * self.n_data_per_sym - len(syms_data)
            if n_pad_sym > 0:
                syms_data = np.concatenate([syms_data, np.zeros(n_pad_sym, dtype=complex)])
            syms_matrix = syms_data.reshape(n_sym, self.n_data_per_sym)

            tx_time = self.modulate_batch(syms_matrix, pilot_value)
            sym_len = self.fft_size + self.cp_len
            H_full  = np.fft.fft(self.h_channels[0][0], n=sym_len)
            TX_F    = np.fft.fft(tx_time, n=sym_len, axis=-1)
            conv    = np.fft.ifft(TX_F * H_full, axis=-1)[:, :sym_len]

            # ── Ruido AWGN en frecuencia (sin artefactos diagonales) ──
            Y = np.fft.fft(conv[:, self.cp_len:], axis=-1) / np.sqrt(self.fft_size)
            sig_power = np.mean(np.abs(Y[:, self.data_sc]) ** 2)
            noise_std = np.sqrt(sig_power / (2.0 * snr_lin))
            Y += noise_std * (np.random.randn(*Y.shape) + 1j*np.random.randn(*Y.shape))

            # ── Estimación de canal con pilotos + interpolación lineal ──
            if not lite_mode:
                self.H_estimated = [[self._estimate_channel_pilots(
                    Y, sym_mask=None, pilot_value=pilot_value)]]

            # ── Ecualización MMSE vectorizada ──
            H_scs  = self.H_real_channels[0][0][self.data_sc]
            denom  = np.abs(H_scs)**2 + sigma2
            eq_batch = Y[:, self.data_sc] * np.conj(H_scs)[None, :] / denom[None, :]

            eq_flat        = eq_batch.reshape(-1)
            n_bits_validos = n_sym * self.n_data_per_sym * self.bps1 - n_pad_sym * self.bps1

            rx_bits_all = symbols_to_bits(eq_flat, self.constellation1, self.bps1)
            rx_bits_all = rx_bits_all[:n_bits_validos]
            if pad > 0:
                rx_bits_all = rx_bits_all[:-pad]

            return rx_bits_all, None, None, None

        # ════════════════════════════════════════
        #  MIMO 2x2 + SIC (con modulación por antena / PARC)
        # ════════════════════════════════════════
        syms_tx1_flat, syms_tx2_flat, pad = bits_to_symbols_dual(
            bits, self.constellation1, self.bps1, self.constellation2, self.bps2)

        n_sym_total = len(syms_tx1_flat)     # símbolos por antena (igual en TX1 y TX2)
        n_sym       = int(np.ceil(n_sym_total / self.n_data_per_sym))
        n_pad_sym   = n_sym * self.n_data_per_sym - n_sym_total
        if n_pad_sym > 0:
            syms_tx1_flat = np.concatenate([syms_tx1_flat, np.zeros(n_pad_sym, dtype=complex)])
            syms_tx2_flat = np.concatenate([syms_tx2_flat, np.zeros(n_pad_sym, dtype=complex)])

        syms_tx1 = syms_tx1_flat.reshape(n_sym, self.n_data_per_sym)
        syms_tx2 = syms_tx2_flat.reshape(n_sym, self.n_data_per_sym)

        # Pilotos ortogonales: TX1 activo en símbolos pares, TX2 en impares
        tx1_time, tx2_time = self.modulate_batch_mimo(syms_tx1, syms_tx2)

        sym_len = self.fft_size + self.cp_len
        H11 = np.fft.fft(self.h_channels[0][0], n=sym_len)
        H12 = np.fft.fft(self.h_channels[0][1], n=sym_len)
        H21 = np.fft.fft(self.h_channels[1][0], n=sym_len)
        H22 = np.fft.fft(self.h_channels[1][1], n=sym_len)

        TX1_F = np.fft.fft(tx1_time, n=sym_len, axis=-1)
        TX2_F = np.fft.fft(tx2_time, n=sym_len, axis=-1)

        conv1 = np.fft.ifft(TX1_F*H11 + TX2_F*H12, axis=-1)[:, :sym_len]
        conv2 = np.fft.ifft(TX1_F*H21 + TX2_F*H22, axis=-1)[:, :sym_len]

        # ── Ruido AWGN en frecuencia ──
        Y1 = np.fft.fft(conv1[:, self.cp_len:], axis=-1) / np.sqrt(self.fft_size)
        Y2 = np.fft.fft(conv2[:, self.cp_len:], axis=-1) / np.sqrt(self.fft_size)

        sig_power = (np.mean(np.abs(Y1[:, self.data_sc])**2) +
                     np.mean(np.abs(Y2[:, self.data_sc])**2)) / 2.0
        noise_std = np.sqrt(sig_power / (2.0 * snr_lin))
        Y1 += noise_std * (np.random.randn(*Y1.shape) + 1j*np.random.randn(*Y1.shape))
        Y2 += noise_std * (np.random.randn(*Y2.shape) + 1j*np.random.randn(*Y2.shape))

        # ── Estimación de canal con pilotos ORTOGONALES ──
        if not lite_mode:
            even_mask = np.arange(0, n_sym, 2)
            odd_mask  = np.arange(1, n_sym, 2)
            H_est_11 = self._estimate_channel_pilots(Y1, sym_mask=even_mask)
            H_est_12 = self._estimate_channel_pilots(Y1, sym_mask=odd_mask)
            H_est_21 = self._estimate_channel_pilots(Y2, sym_mask=even_mask)
            H_est_22 = self._estimate_channel_pilots(Y2, sym_mask=odd_mask)
            self.H_estimated = [[H_est_11, H_est_12],
                                [H_est_21, H_est_22]]

        # ── Detección MMSE-SIC vectorizada por subportadora ──
        # NOTA IMPORTANTE: la constelación usada para "cortar" (slicing) cada
        # flujo es SIEMPRE la de su antena física de origen (constellation1
        # para el stream de TX1, constellation2 para el de TX2),
        # independientemente de cuál se detecte primero o segundo en el SIC.
        # El orden de detección (norm1 vs norm2) puede cambiar subportadora
        # a subportadora por el desvanecimiento selectivo en frecuencia;
        # la modulación asignada a cada antena, en cambio, es fija.
        eq_stream1 = np.zeros((n_sym, self.n_data_per_sym), dtype=complex)
        eq_stream2 = np.zeros((n_sym, self.n_data_per_sym), dtype=complex)

        for idx, sc in enumerate(self.data_sc):
            H = np.array([
                [self.H_real_channels[0][0][sc], self.H_real_channels[0][1][sc]],
                [self.H_real_channels[1][0][sc], self.H_real_channels[1][1][sc]]
            ])
            norm1 = np.sum(np.abs(H[:, 0])**2)
            norm2 = np.sum(np.abs(H[:, 1])**2)
            H_H = H.conj().T
            W   = np.linalg.inv(H_H @ H + sigma2*np.eye(2)) @ H_H

            y = np.vstack([Y1[:, sc], Y2[:, sc]])  # (2, n_sym)

            if norm1 >= norm2:
                x1_soft = W[0, :] @ y
                dists1  = np.abs(x1_soft[:, None] - self.constellation1[None, :])
                x1_hard = self.constellation1[np.argmin(dists1, axis=1)]
                y_prime = y - H[:, 0:1] * x1_hard[None, :]
                h2 = H[:, 1:2]
                w2 = h2.conj().T / (np.sum(np.abs(h2)**2) + sigma2)
                x2_soft = w2 @ y_prime
                eq_stream1[:, idx] = x1_soft
                eq_stream2[:, idx] = x2_soft.flatten()
            else:
                x2_soft = W[1, :] @ y
                dists2  = np.abs(x2_soft[:, None] - self.constellation2[None, :])
                x2_hard = self.constellation2[np.argmin(dists2, axis=1)]
                y_prime = y - H[:, 1:2] * x2_hard[None, :]
                h1 = H[:, 0:1]
                w1 = h1.conj().T / (np.sum(np.abs(h1)**2) + sigma2)
                x1_soft = w1 @ y_prime
                eq_stream1[:, idx] = x1_soft.flatten()
                eq_stream2[:, idx] = x2_soft

        sym1_rx = eq_stream1.reshape(-1)[:n_sym_total]
        sym2_rx = eq_stream2.reshape(-1)[:n_sym_total]

        rx_bits_all = symbols_to_bits_dual(sym1_rx, sym2_rx,
                                            self.constellation1, self.bps1,
                                            self.constellation2, self.bps2)
        if pad > 0:
            rx_bits_all = rx_bits_all[:-pad]

        return rx_bits_all, None, None, None


# ─────────────────────────────────────────────
#  INTERFAZ GRÁFICA TKINTER
# ─────────────────────────────────────────────
class App:
    def on_closing(self):
        self.running = False
        self.root.destroy()
        import sys
        sys.exit(0)

    def __init__(self, root):
        self.root = root
        self.root.title("Simulador MIMO 2x2 con MMSE-SIC vs SISO")
        self.root.geometry("1240x860")

        default_font = tkfont.nametofont("TkDefaultFont")
        default_font.configure(size=11)

        style = ttk.Style(self.root)
        font_family = default_font.cget("family")
        font_size   = default_font.cget("size")
        style.configure("TLabel",          font=(font_family, font_size))
        style.configure("TButton",         font=(font_family, font_size))
        style.configure("TEntry",          font=(font_family, font_size))
        style.configure("TCombobox",       font=(font_family, font_size))
        style.configure("TLabelframe.Label", font=(font_family, font_size+1, "bold"))

        self.font_family = font_family
        self.font_size   = font_size
        self.ui_font     = (font_family, font_size)

        self.running = True
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.img_path   = ""
        self.mc_history = {"QPSK": {}, "16QAM": {}, "64QAM": {}}

        self.fig_mc, self.axes_mc = plt.subplots(1, 3, figsize=(12, 4.8), sharey=False)
        self.fig_mc.patch.set_facecolor("#f8f9fa")

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True)

        self.tab_main       = ttk.Frame(self.notebook)
        self.tab_montecarlo = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_main,       text="Transmisión General / Imagen")
        self.notebook.add(self.tab_montecarlo, text="Simulación Montecarlo")

        self.setup_tab_main()
        self.setup_tab_montecarlo()

    def setup_tab_main(self):
        ctrl_frame = ttk.LabelFrame(self.tab_main, text=" Parámetros del Sistema ", padding=10)
        ctrl_frame.pack(side='left', fill='y', padx=10, pady=10)

        ttk.Label(ctrl_frame, text="Configuración Esquema:").grid(row=0, column=0, sticky='w', pady=4)
        self.combo_mode = ttk.Combobox(ctrl_frame, values=["SISO", "MIMO 2x2 + SIC"],
                                       state="readonly", width=15, font=self.ui_font)
        self.combo_mode.set("MIMO 2x2 + SIC")
        self.combo_mode.grid(row=0, column=1, pady=4)
        self.combo_mode.bind("<<ComboboxSelected>>", self.update_antenna_controls)

        ttk.Label(ctrl_frame, text="Modulación TX1 (o única):").grid(row=1, column=0, sticky='w', pady=4)
        self.combo_mod = ttk.Combobox(ctrl_frame, values=["QPSK", "16QAM", "64QAM"],
                                      state="readonly", width=15, font=self.ui_font)
        self.combo_mod.set("16QAM")
        self.combo_mod.grid(row=1, column=1, pady=4)

        ttk.Label(ctrl_frame, text="Modo de Antenas (MIMO):").grid(row=2, column=0, sticky='w', pady=4)
        self.combo_antenna_mode = ttk.Combobox(
            ctrl_frame,
            values=["Misma modulación (ambas antenas)", "Modulación adaptativa (por antena)"],
            state="readonly", width=15, font=self.ui_font)
        self.combo_antenna_mode.set("Misma modulación (ambas antenas)")
        self.combo_antenna_mode.grid(row=2, column=1, pady=4)
        self.combo_antenna_mode.bind("<<ComboboxSelected>>", self.update_antenna_controls)

        ttk.Label(ctrl_frame, text="Modulación TX2 (si adaptativa):").grid(row=3, column=0, sticky='w', pady=4)
        self.combo_mod2 = ttk.Combobox(ctrl_frame, values=["QPSK", "16QAM", "64QAM"],
                                       state="disabled", width=15, font=self.ui_font)
        self.combo_mod2.set("64QAM")
        self.combo_mod2.grid(row=3, column=1, pady=4)

        ttk.Label(ctrl_frame, text="Ancho de Banda (MHz):").grid(row=4, column=0, sticky='w', pady=4)
        self.combo_bw = ttk.Combobox(ctrl_frame,
                                     values=["1.4","3.0","5.0","10.0","15.0","20.0"],
                                     state="readonly", width=15, font=self.ui_font)
        self.combo_bw.set("5.0")
        self.combo_bw.grid(row=4, column=1, pady=4)

        ttk.Label(ctrl_frame, text="Prefijo Cíclico:").grid(row=5, column=0, sticky='w', pady=4)
        self.combo_cp = ttk.Combobox(ctrl_frame, values=["normal", "extendido"],
                                     state="readonly", width=15, font=self.ui_font)
        self.combo_cp.set("normal")
        self.combo_cp.grid(row=5, column=1, pady=4)

        ttk.Label(ctrl_frame, text="SNR de Prueba (dB):").grid(row=6, column=0, sticky='w', pady=4)
        self.entry_snr = ttk.Entry(ctrl_frame, width=16, font=self.ui_font)
        self.entry_snr.insert(0, "12.0")
        self.entry_snr.grid(row=6, column=1, pady=4)

        ttk.Button(ctrl_frame, text="Seleccionar Imagen",
                   command=self.load_image).grid(row=7, column=0, columnspan=2, pady=15, sticky='we')
        self.lbl_img = ttk.Label(ctrl_frame, text="Sin imagen cargada", foreground="red")
        self.lbl_img.grid(row=8, column=0, columnspan=2, pady=2)

        ttk.Button(ctrl_frame, text="Simular Transmisión",
                   command=self.run_main_simulation).grid(row=9, column=0, columnspan=2, pady=15, sticky='we')

        self.plot_frame = ttk.Frame(self.tab_main)
        self.plot_frame.pack(side='right', fill='both', expand=True, padx=10, pady=10)

        self.plot_canvas = tk.Canvas(self.plot_frame, highlightthickness=0)
        self.plot_canvas.pack(side='left', fill='both', expand=True)

        self.plot_scrollbar = ttk.Scrollbar(self.plot_frame, orient='vertical',
                                            command=self.plot_canvas.yview)
        self.plot_scrollbar.pack(side='right', fill='y')

        self.plot_canvas.configure(yscrollcommand=self.plot_scrollbar.set)
        self.plot_inner = ttk.Frame(self.plot_canvas)
        self.plot_canvas.create_window((0, 0), window=self.plot_inner, anchor='nw')

        self.plot_inner.bind('<Configure>', lambda event: self.plot_canvas.configure(
            scrollregion=self.plot_canvas.bbox('all')))
        self.plot_canvas.bind('<Configure>', lambda event: self.plot_canvas.itemconfig(
            self.plot_canvas.find_all()[0], width=event.width) if self.plot_canvas.find_all() else None)

        # Estado inicial correcto de los controles de antena
        self.update_antenna_controls()

    def update_antenna_controls(self, event=None):
        """Habilita/deshabilita el selector de modulación adaptativa según
        el esquema (SISO no tiene segunda antena) y el modo elegido."""
        is_mimo = self.combo_mode.get() == "MIMO 2x2 + SIC"

        if is_mimo:
            self.combo_antenna_mode.config(state="readonly")
        else:
            self.combo_antenna_mode.set("Misma modulación (ambas antenas)")
            self.combo_antenna_mode.config(state="disabled")

        is_adaptive = is_mimo and self.combo_antenna_mode.get().startswith("Modulación adaptativa")
        self.combo_mod2.config(state="readonly" if is_adaptive else "disabled")

    def setup_tab_montecarlo(self):
        m_frame = ttk.LabelFrame(self.tab_montecarlo,
                                 text=" Comparativa de Robustez (SISO vs MIMO) ", padding=10)
        m_frame.pack(side='top', fill='x', padx=10, pady=10)

        info_txt = (f"Escenario fijo: BW = {MC_BW_MHZ} MHz · CP = {MC_CP_TYPE} · "
                    f"{MC_ITERATIONS} iteraciones por punto.\n"
                    "Al ejecutar, se graficará la comparativa BER vs SNR entre SISO y MIMO 2x2 + SIC.\n"
                    "(Esta pestaña usa la misma modulación en ambas antenas; la modulación adaptativa "
                    "por antena está disponible en la pestaña de Transmisión General.)")
        ttk.Label(m_frame, text=info_txt, wraplength=1100, foreground="#555555",
                  font=(self.font_family, self.font_size)).grid(
                      row=0, column=0, columnspan=3, padx=5, pady=(0,8), sticky='w')

        self.btn_mc_qpsk = ttk.Button(m_frame, text="Ejecutar QPSK",
                                      command=lambda: self.run_select_montecarlo("QPSK"))
        self.btn_mc_qpsk.grid(row=1, column=0, padx=5, pady=5, sticky='we')

        self.btn_mc_16qam = ttk.Button(m_frame, text="Ejecutar 16-QAM",
                                       command=lambda: self.run_select_montecarlo("16QAM"))
        self.btn_mc_16qam.grid(row=1, column=1, padx=5, pady=5, sticky='we')

        self.btn_mc_64qam = ttk.Button(m_frame, text="Ejecutar 64-QAM",
                                       command=lambda: self.run_select_montecarlo("64QAM"))
        self.btn_mc_64qam.grid(row=1, column=2, padx=5, pady=5, sticky='we')

        self.lbl_mc_status = ttk.Label(m_frame, text="Esperando ejecución...",
                                       foreground="#0055ff",
                                       font=("TkDefaultFont", 9, "bold"))
        self.lbl_mc_status.grid(row=2, column=0, columnspan=3, padx=5, pady=2, sticky='w')

        self.mc_progress = ttk.Progressbar(m_frame, orient='horizontal',
                                           mode='determinate', length=400)
        self.mc_progress.grid(row=3, column=0, columnspan=3, padx=5, pady=(2,5), sticky='we')

        self.canvas_mc_frame = ttk.Frame(self.tab_montecarlo)
        self.canvas_mc_frame.pack(side='bottom', fill='both', expand=True, padx=10, pady=10)

        self.canvas_mc = FigureCanvasTkAgg(self.fig_mc, master=self.canvas_mc_frame)
        self.canvas_mc.get_tk_widget().pack(fill='both', expand=True)
        self.render_empty_mc_plots()

    def render_empty_mc_plots(self):
        modulations = ["QPSK", "16QAM", "64QAM"]
        for idx, ax in enumerate(self.axes_mc):
            ax.clear()
            ax.set_facecolor("#fbfcfe")
            ax.set_title(f"Modulación {modulations[idx]}", fontweight="bold",
                         fontsize=(self.font_size + 2))
            ax.set_xlabel("SNR (dB)",         fontsize=self.font_size)
            ax.set_ylabel("BER",              fontsize=self.font_size)
            ax.grid(True, which="both", linestyle="--", alpha=0.5)
            ax.set_yscale('log')
            ax.set_ylim(1e-5, 1.2)
            ax.set_xlim(0, 25)
        self.fig_mc.suptitle("Análisis Montecarlo: SISO vs MIMO 2x2 + SIC",
                             fontweight="bold", fontsize=(self.font_size + 4))
        self.canvas_mc.draw()

    def load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            self.img_path = path
            self.lbl_img.config(text=os.path.basename(path), foreground="green")

    def run_main_simulation(self):
        if not self.img_path:
            messagebox.showwarning("Advertencia", "Por favor seleccione una imagen base primero.")
            return

        self.root.update()

        try:
            mode    = self.combo_mode.get()
            mod_tx1 = self.combo_mod.get()
            bw      = float(self.combo_bw.get())
            cp      = self.combo_cp.get()
            snr     = float(self.entry_snr.get())
        except ValueError:
            messagebox.showerror("Error", "Revise los datos numéricos de entrada.")
            return

        is_adaptive = (mode == "MIMO 2x2 + SIC" and
                       self.combo_antenna_mode.get().startswith("Modulación adaptativa"))
        mod_tx2 = self.combo_mod2.get() if is_adaptive else None

        img   = Image.open(self.img_path).convert("RGB")
        arr   = np.array(img, dtype=np.uint8)
        shape = arr.shape
        bits  = np.unpackbits(arr.flatten())

        ofdm = MIMO_SIC_OFDMSystem(bw_mhz=bw, mod=mod_tx1, cp_type=cp, mode=mode,
                                    snr_db=snr, mod_tx2=mod_tx2)

        t_ini = time.perf_counter()
        rx_bits, _, _, _ = ofdm.transmit_bits(bits)
        t_fin = time.perf_counter()
        tx_time_ms = (t_fin - t_ini) * 1000.0

        min_len    = min(len(bits), len(rx_bits))
        bit_errors = int(np.sum(bits[:min_len] != rx_bits[:min_len]))
        ber        = bit_errors / len(bits)

        n_bytes     = shape[0]*shape[1]*shape[2]
        bits_needed = n_bytes * 8
        if len(rx_bits) < bits_needed:
            rx_bits = np.pad(rx_bits, (0, bits_needed - len(rx_bits)))
        img_rx_arr = np.packbits(rx_bits[:bits_needed]).reshape(shape)
        img_recv   = Image.fromarray(img_rx_arr.astype(np.uint8))

        for widget in self.plot_inner.winfo_children():
            widget.destroy()

        freqs_sorted = ofdm.data_freqs_khz[ofdm._data_sort]
        tiempo_str   = f"{tx_time_ms:.1f} ms" if tx_time_ms < 1000 else f"{tx_time_ms/1000:.2f} s"

        # ── Métricas de rendimiento (Reales y Shannon) ─────────────────────
        snr_lin       = 10 ** (snr / 10)
        cap_siso      = np.log2(1 + snr_lin)
        cap_mimo      = 2 * np.log2(1 + snr_lin / 2)
        capacidad     = cap_siso if mode == "SISO" else cap_mimo
        n_streams     = 1      if mode == "SISO" else 2
        
        # ─── CÁLCULO DEL THROUGHPUT REAL BASADO EN MODULACIÓN ADAPTATIVA ───
        T_ofdm_sym = (1 / 15e3) + CP_TYPES[cp]  # Aprox 71.4 microsegundos
        sym_per_sec = 1 / T_ofdm_sym            # Cuántos símbolos OFDM caben en 1 segundo
        
        if mode == "SISO":
            bits_per_ofdm_sym = ofdm.n_data_per_sym * ofdm.bps
            mod_str = ofdm.mod
        elif mode == "MIMO Fijo":
            bits_per_ofdm_sym = ofdm.n_data_per_sym * (ofdm.bps * 2)
            mod_str = f"{ofdm.mod} + {ofdm.mod}"
        else: # "MIMO Adaptativo"
            # Extraemos los bits por símbolo que el algoritmo adaptativo decidió usar
            bps_ant1 = ofdm.bps1 if hasattr(ofdm, 'bps1') else ofdm.bps
            bps_ant2 = ofdm.bps2 if hasattr(ofdm, 'bps2') else ofdm.bps
            
            bits_per_ofdm_sym = ofdm.n_data_per_sym * (bps_ant1 + bps_ant2)
            
            mod1_str = ofdm.mod1 if hasattr(ofdm, 'mod1') else ofdm.mod
            mod2_str = ofdm.mod2 if hasattr(ofdm, 'mod2') else ofdm.mod
            mod_str = f"{mod1_str} + {mod2_str} (Adaptativo)"
            
        # Throughput Nominal (Velocidad máxima de la configuración en Mbps)
        tp_nominal_mbps = (bits_per_ofdm_sym * sym_per_sec) / 1e6
        # Throughput Efectivo (Velocidad real restando errores de bit)
        tp_efectivo_mbps = tp_nominal_mbps * (1 - ber)
        
        ganancia_x    = cap_mimo / cap_siso
        
        # Corregido: Usamos ofdm.mod en lugar de mod1/mod2
        mod_str = ofdm.mod if mode == "SISO" else f"{ofdm.mod} + {ofdm.mod}"

        def make_stats():
            lines = [
                f"{'Esquema:':<16} {mode}",
                f"{'Modulación:':<16} {mod_str}",
                f"{'Ancho Banda:':<16} {bw} MHz",
                f"{'Flujos TX:':<16} {n_streams}",
                f"{'SNR de prueba:':<16} {snr} dB",
                f"{'Errores bit:':<16} {bit_errors}",
                f"{'BER obtenida:':<16} {ber:.4e}",
                f"{'Tiempo Sim:':<16} {tiempo_str}",
                "",
                "── Rendimiento Real del Sistema ──",
                f"{'Throughput Nominal:':<16} {tp_nominal_mbps:.2f} Mbps",
                
            ]
            if mode != "SISO":
                lines += [
                    f"{'Ganancia Ideal:':<16} ×{ganancia_x:.2f}",
                ]
            return lines

        def render_stats(ax_st):
            ax_st.axis("off")
            ax_st.text(
                0.03, 0.98, "\n".join(make_stats()),
                fontsize=self.font_size,
                fontweight="bold",
                color="#333333",
                transform=ax_st.transAxes,
                va="top",
                linespacing=1.35,
                family="monospace"
            )

        if mode == "SISO":
            # ════════════════════════════════════════════
            #  Layout SISO: 2 filas × 3 columnas
            #  Fila 0: gráfica de canal (ancho completo)
            #  Fila 1: img original | img recibida | stats
            # ════════════════════════════════════════════
            fig = plt.figure(figsize=(11, 7.5))
            fig.patch.set_facecolor("#f8f9fa")
            gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.3)

            ax_ch = fig.add_subplot(gs[0, :])
            H_real = np.abs(ofdm.H_real_channels[0][0][ofdm.data_sc])[ofdm._data_sort]
            ax_ch.plot(freqs_sorted, H_real, color="#0055ff", lw=1.8, label="|H₁₁(f)| Real")
            if ofdm.H_estimated is not None:
                H_est = np.abs(ofdm.H_estimated[0][0])[ofdm._data_sort]
                ax_ch.plot(freqs_sorted, H_est, color="#e63000", lw=1.4,
                           linestyle="--", label="|H₁₁(f)| Estimado (LS)")
            ax_ch.set_title("Canal de Radio en Frecuencia (SISO)",
                            fontweight="bold", fontsize=self.font_size + 2)
            ax_ch.set_xlabel("Frecuencia (kHz)", fontsize=self.font_size)
            ax_ch.set_ylabel("|H(f)|",           fontsize=self.font_size)
            ax_ch.grid(True, linestyle="--", alpha=0.5)
            ax_ch.legend(fontsize=self.font_size)

            ax_orig = fig.add_subplot(gs[1, 0])
            ax_orig.imshow(img);  ax_orig.axis("off")
            ax_orig.set_title("Imagen Original", fontweight="bold", fontsize=self.font_size + 2)

            ax_recv = fig.add_subplot(gs[1, 1])
            ax_recv.imshow(img_recv);  ax_recv.axis("off")
            ax_recv.set_title("Recibida (SISO)", fontweight="bold", fontsize=self.font_size + 2)

            render_stats(fig.add_subplot(gs[1, 2]))

        else:
            # ════════════════════════════════════════════
            #  Layout MIMO 2x2: 3 filas × 3 columnas
            #
            #  Fila 0: Canal RX1 — H11 y H12 (TX1→RX1, TX2→RX1)
            #  Fila 1: Canal RX2 — H21 y H22 (TX1→RX2, TX2→RX2)
            #  Fila 2: img original | img recibida | stats
            # ════════════════════════════════════════════
            fig = plt.figure(figsize=(11, 10.2))
            fig.patch.set_facecolor("#f8f9fa")
            gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.3)

            # Paleta consistente:
            #   TX1 → azul (real sólido, estimado discontinuo más claro)
            #   TX2 → rojo (real sólido, estimado discontinuo naranja)
            C = {
                "TX1_real": "#0055ff", "TX1_est": "#66aaff",
                "TX2_real": "#cc0000", "TX2_est": "#ff8800",
            }

            for row, rx_label in enumerate(["RX1", "RX2"]):
                r = row  # índice de antena receptora (0 o 1)
                ax = fig.add_subplot(gs[row, :])

                for t, tx_label in enumerate(["TX1", "TX2"]):
                    tag      = f"H{r+1}{t+1}"          # H11, H12, H21, H22
                    c_real   = C[f"TX{t+1}_real"]
                    c_est    = C[f"TX{t+1}_est"]

                    H_real = np.abs(ofdm.H_real_channels[r][t][ofdm.data_sc])[ofdm._data_sort]
                    ax.plot(freqs_sorted, H_real, color=c_real, lw=1.8,
                            label=f"|{tag}(f)| Real  ({tx_label}→{rx_label})")

                    if ofdm.H_estimated is not None:
                        H_est = np.abs(ofdm.H_estimated[r][t])[ofdm._data_sort]
                        ax.plot(freqs_sorted, H_est, color=c_est, lw=1.3,
                                linestyle="--",
                                label=f"|{tag}(f)| Estimado (LS)")

                ax.set_title(f"Canales hacia {rx_label}  (MIMO 2x2 + SIC)",
                             fontweight="bold", fontsize=self.font_size + 1)
                ax.set_xlabel("Frecuencia (kHz)", fontsize=self.font_size)
                ax.set_ylabel("|H(f)|",           fontsize=self.font_size)
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend(fontsize=self.font_size - 1, ncol=2, loc="upper right")

            # Fila 2: imágenes y estadísticas
            ax_orig = fig.add_subplot(gs[2, 0])
            ax_orig.imshow(img);  ax_orig.axis("off")
            ax_orig.set_title("Imagen Original", fontweight="bold", fontsize=self.font_size + 2)

            ax_recv = fig.add_subplot(gs[2, 1])
            ax_recv.imshow(img_recv);  ax_recv.axis("off")
            ax_recv.set_title("Recibida (MIMO 2x2 + SIC)",
                              fontweight="bold", fontsize=self.font_size + 2)

            render_stats(fig.add_subplot(gs[2, 2]))

        canvas = FigureCanvasTkAgg(fig, master=self.plot_inner)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)

    def run_select_montecarlo(self, target_mod):
        if not self.img_path:
            messagebox.showwarning("Advertencia",
                "Cargue una imagen en la primera pestaña antes de ejecutar Montecarlo.")
            return

        self.btn_mc_qpsk.config(state="disabled")
        self.btn_mc_16qam.config(state="disabled")
        self.btn_mc_64qam.config(state="disabled")

        iterations = MC_ITERATIONS
        bw = MC_BW_MHZ
        cp = MC_CP_TYPE

        img = Image.open(self.img_path).convert("RGB")
        arr = np.array(img, dtype=np.uint8)
        tx_bits_image = np.unpackbits(arr.flatten())
        n_bits_image  = len(tx_bits_image)

        snr_axis      = np.arange(0, 26, 2.5)
        esquemas_test = ["SISO", "MIMO 2x2 + SIC"]
        modulations   = ["QPSK", "16QAM", "64QAM"]

        total_steps = len(esquemas_test) * len(snr_axis) * iterations
        self.mc_progress.config(maximum=total_steps, value=0)
        step_count   = 0
        t_start_proc = time.perf_counter()

        colors_esq = {"SISO": "#0055ff", "MIMO 2x2 + SIC": "#ff5500"}

        for mode in esquemas_test:
            if not self.running: break
            total_errors = np.zeros(len(snr_axis), dtype=np.int64)
            total_bits   = np.zeros(len(snr_axis), dtype=np.int64)

            for it in range(iterations):
                if not self.running: break
                ofdm_sim = MIMO_SIC_OFDMSystem(bw_mhz=bw, mod=target_mod,
                                               cp_type=cp, mode=mode, snr_db=0)

                for snr_idx, snr in enumerate(snr_axis):
                    if not self.running: break

                    t_elapsed   = time.perf_counter() - t_start_proc
                    t_restante  = (t_elapsed / max(step_count,1)) * (total_steps - step_count)

                    self.lbl_mc_status.config(
                        text=f"Procesando: {target_mod} | Esquema: {mode} | "
                             f"SNR: {snr} dB | Iter: {it+1}/{iterations}\n"
                             f"Transcurrido: {t_elapsed/60:.2f} min  "
                             f"Est. restante: {t_restante/60:.2f} min")
                    self.mc_progress.config(value=step_count)
                    self.root.update()

                    ofdm_sim.snr_db = snr
                    rx_bits, _, _, _ = ofdm_sim.transmit_bits(tx_bits_image, lite_mode=True)

                    min_l = min(n_bits_image, len(rx_bits))
                    total_errors[snr_idx] += int(np.sum(tx_bits_image[:min_l] != rx_bits[:min_l]))
                    total_bits[snr_idx]   += min_l
                    del rx_bits
                    step_count += 1

                del ofdm_sim
                gc.collect()

            ber_results = np.where(total_bits > 0, total_errors / total_bits, 1.0)
            self.mc_history[target_mod][mode] = (snr_axis, ber_results)

        for idx, mod_name in enumerate(modulations):
            ax = self.axes_mc[idx]
            if self.mc_history[mod_name]:
                ax.clear()
                ax.set_facecolor("#fbfcfe")
                ax.set_title(f"Modulación {mod_name}", fontweight="bold",
                             fontsize=(self.font_size + 2))
                ax.set_xlabel("SNR (dB)", fontsize=self.font_size)
                ax.set_ylabel("BER",      fontsize=self.font_size)
                ax.grid(True, which="both", linestyle="--", alpha=0.5)
                ax.set_yscale('log')
                ax.set_xlim(0, 25)

                all_y = []
                for mode_cfg, (x_data, y_data) in self.mc_history[mod_name].items():
                    ax.semilogy(x_data, y_data, 'o-', label=mode_cfg,
                                color=colors_esq[mode_cfg], lw=2)
                    all_y.extend(y_data[y_data > 0])

                if all_y:
                    ax.set_ylim(max(1e-6, min(all_y)*0.2), min(1.2, max(all_y)*2))
                else:
                    ax.set_ylim(1e-5, 1.2)
                ax.legend(fontsize=self.font_size, loc="upper right")

        self.fig_mc.canvas.draw_idle()
        self.root.update_idletasks()

        self.lbl_mc_status.config(
            text=f"¡Simulación completada para {target_mod}!", foreground="#27ae60")
        self.mc_progress.config(value=total_steps)

        self.btn_mc_qpsk.config(state="normal")
        self.btn_mc_16qam.config(state="normal")
        self.btn_mc_64qam.config(state="normal")


# ─────────────────────────────────────────────────────────────────────────────
#  FUNCIÓN PÚBLICA DE MONTECARLO — importable desde app.py (Flask)
#
#  Es un generador que yield-ea un dict por cada paso del bucle.
#  app.py lo consume y convierte cada dict en un evento SSE.
#  La lógica es exactamente la misma que run_select_montecarlo() de la GUI,
#  pero sin ninguna dependencia de Tkinter.
#
#  Uso desde app.py:
#      from MIMO import montecarlo_steps
#      for step in montecarlo_steps(modulations, tx_bits):
#          if step["type"] == "progress": ...
#          if step["type"] == "result":   ...
# ─────────────────────────────────────────────────────────────────────────────
def montecarlo_steps(modulations, tx_bits_image,
                     snr_axis=None,
                     iterations=MC_ITERATIONS,
                     bw=MC_BW_MHZ,
                     cp=MC_CP_TYPE):
    """
    Generador de pasos de Montecarlo.

    Parámetros
    ----------
    modulations    : list[str]   p.ej. ["QPSK"] o ["QPSK","16QAM","64QAM"]
    tx_bits_image  : np.ndarray  bits de la imagen de prueba (uint8)
    snr_axis       : np.ndarray  array de valores SNR en dB (default 0..25 step 2.5)
    iterations     : int         iteraciones por punto SNR
    bw             : float       ancho de banda en MHz
    cp             : str         "normal" o "extendido"

    Yields
    ------
    dict con "type" == "progress"  →  info de progreso por cada paso SNR
    dict con "type" == "result"    →  BER final por modulación+modo al terminar
    """
    if snr_axis is None:
        snr_axis = np.arange(0, 26, 2.5)

    tx_bits_image = np.asarray(tx_bits_image, dtype=np.uint8)
    bit_count     = len(tx_bits_image)
    modes         = ["SISO", "MIMO 2x2 + SIC"]

    total_steps = len(modulations) * len(modes) * len(snr_axis) * iterations
    step_count  = 0
    t_start     = time.perf_counter()

    for mod_name in modulations:
        for mode_name in modes:
            total_errors = np.zeros(len(snr_axis), dtype=np.int64)
            total_bits_c = np.zeros(len(snr_axis), dtype=np.int64)

            for it in range(iterations):
                ofdm_sim = MIMO_SIC_OFDMSystem(
                    bw_mhz=bw, mod=mod_name,
                    cp_type=cp, mode=mode_name, snr_db=0)

                for snr_idx, snr_val in enumerate(snr_axis):
                    ofdm_sim.snr_db = float(snr_val)
                    rx_bits, _, _, _ = ofdm_sim.transmit_bits(
                        tx_bits_image, lite_mode=True)

                    min_l = min(bit_count, len(rx_bits))
                    total_errors[snr_idx] += int(
                        np.sum(tx_bits_image[:min_l] != rx_bits[:min_l]))
                    total_bits_c[snr_idx] += min_l

                    step_count += 1
                    elapsed   = time.perf_counter() - t_start
                    remaining = (elapsed / step_count) * (total_steps - step_count)

                    # Evento de progreso — app.py lo convierte en SSE
                    yield {
                        "type":      "progress",
                        "mod":       mod_name,
                        "mode":      mode_name,
                        "snr":       float(snr_val),
                        "iter":      it + 1,
                        "pct":       round(step_count / total_steps * 100, 1),
                        "elapsed":   round(elapsed, 1),
                        "remaining": round(remaining, 1),
                    }

            ber_arr = np.where(
                total_bits_c > 0, total_errors / total_bits_c, 1.0)

            # Evento de resultado — app.py construye la gráfica con esto
            yield {
                "type":     "result",
                "mod":      mod_name,
                "mode":     mode_name,
                "snr_axis": snr_axis.tolist(),
                "ber":      ber_arr.tolist(),
            }


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
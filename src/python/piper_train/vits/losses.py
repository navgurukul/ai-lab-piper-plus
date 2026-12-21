import logging

import torch
from librosa.filters import mel as librosa_mel_fn
from torch.nn import functional as F


_LOGGER = logging.getLogger(__name__)


def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g, strict=False):
        for rl, gl in zip(dr, dg, strict=False):
            rl = rl.float().detach()
            gl = gl.float()
            loss += torch.mean(torch.abs(rl - gl))

    return loss * 2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs, strict=False):
        dr = dr.float()
        dg = dg.float()
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg**2)
        loss += r_loss + g_loss
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())

    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    loss = 0
    gen_losses = []
    for dg in disc_outputs:
        dg = dg.float()
        l_dg = torch.mean((1 - dg) ** 2)
        gen_losses.append(l_dg)
        loss += l_dg

    return loss, gen_losses


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    """
    z_p, logs_q: [b, h, t_t]
    m_p, logs_p: [b, h, t_t]
    """
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()

    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl = torch.sum(kl * z_mask)
    l_kl = kl / torch.sum(z_mask)
    return l_kl


def speaker_consistency_loss(gen_embedding, ref_embedding):
    """Speaker Consistency Loss (SCL) — コサイン類似度ベースの話者一貫性損失

    Parameters
    ----------
    gen_embedding : torch.Tensor
        生成音声から抽出した話者埋め込み [B, D]
    ref_embedding : torch.Tensor
        参照音声の話者埋め込み [B, D]

    Returns
    -------
    torch.Tensor
        スカラー損失値 (範囲: 0-2, 0が完全一致)
    """
    # NaN/Infチェック: CAM++ ONNX出力が異常な場合は0を返す
    if torch.isnan(gen_embedding).any() or torch.isnan(ref_embedding).any():
        return torch.tensor(0.0, device=gen_embedding.device)
    return 1.0 - F.cosine_similarity(gen_embedding, ref_embedding, dim=-1).mean()


def dino_loss(student_emb, teacher_emb, center, tau_s=0.1, tau_t=0.07):
    """DINO自己蒸留損失 — 話者埋め込み空間の正則化

    Parameters
    ----------
    student_emb : torch.Tensor
        学生ネットワーク出力 [B, D]
    teacher_emb : torch.Tensor
        教師ネットワーク出力 [B, D] (通常は detach 済み)
    center : torch.Tensor
        EMA センター [D]
    tau_s : float
        学生温度パラメータ (default: 0.1)
    tau_t : float
        教師温度パラメータ (default: 0.07)

    Returns
    -------
    torch.Tensor
        スカラー損失値 (正の値、NaN/Inf 時は 0)
    """
    # NaN/Inf を入力段階で検出し、後段でロガーが原因を切り分けられるようにする。
    # PyTorch の clamp は NaN を素通しするため、上流から NaN が伝播してきた場合は
    # log_softmax → NaN → loss=0 マスクで「DINO が黙って機能停止する」状態に陥る。
    # 既知の現象 (multi-6lang スクラッチで step ~1249 から発生)。
    if not torch.isfinite(student_emb).all():
        _LOGGER.warning(
            "dino_loss: student_emb has non-finite values "
            "(NaN=%d, Inf=%d, total=%d). Returning 0.",
            int(torch.isnan(student_emb).sum().item()),
            int(torch.isinf(student_emb).sum().item()),
            student_emb.numel(),
        )
        return torch.tensor(0.0, device=student_emb.device)
    if not torch.isfinite(teacher_emb).all():
        _LOGGER.warning(
            "dino_loss: teacher_emb has non-finite values "
            "(NaN=%d, Inf=%d). Returning 0.",
            int(torch.isnan(teacher_emb).sum().item()),
            int(torch.isinf(teacher_emb).sum().item()),
        )
        return torch.tensor(0.0, device=student_emb.device)
    if not torch.isfinite(center).all():
        _LOGGER.warning("dino_loss: dino_center has non-finite values. Returning 0.")
        return torch.tensor(0.0, device=student_emb.device)

    # Clamp softmax inputs to prevent exp overflow (NaN fix #8)
    student_logits = (student_emb / tau_s).clamp(min=-50.0, max=50.0)
    teacher_logits = ((teacher_emb - center.to(teacher_emb.dtype)) / tau_t).clamp(
        min=-50.0, max=50.0
    )
    student_out = F.log_softmax(student_logits, dim=-1)
    teacher_out = F.softmax(teacher_logits, dim=-1)
    loss = -(teacher_out * student_out).sum(dim=-1).mean()
    # NaN防止: 損失が異常な場合は0を返す (上流チェックで漏れた数値発散の最終ガード)
    if torch.isnan(loss) or torch.isinf(loss):
        _LOGGER.warning(
            "dino_loss: post-softmax loss is non-finite "
            "(student_emb stats: min=%.3f max=%.3f, teacher_emb: min=%.3f max=%.3f). "
            "Returning 0.",
            float(student_emb.min()),
            float(student_emb.max()),
            float(teacher_emb.min()),
            float(teacher_emb.max()),
        )
        return torch.tensor(0.0, device=student_emb.device)
    return loss


# ---------------------------------------------------------------------------
# Pre-computed mel filterbank cache (keyed by (n_fft, n_mels, sr, fmin, fmax))
# ---------------------------------------------------------------------------
_mel_basis_cache: dict[tuple, torch.Tensor] = {}


def _get_mel_basis(
    n_fft: int = 1024,
    n_mels: int = 80,
    sample_rate: int = 22050,
    fmin: float = 0.0,
    fmax: float | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a mel filterbank matrix, caching across calls."""
    key = (n_fft, n_mels, sample_rate, fmin, fmax)
    if key not in _mel_basis_cache:
        fb = librosa_mel_fn(
            sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
        )
        _mel_basis_cache[key] = torch.from_numpy(fb)
    basis = _mel_basis_cache[key]
    if device is not None:
        basis = basis.to(device=device, dtype=dtype)
    return basis


def mel_speaker_consistency_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    n_fft: int = 1024,
    n_mels: int = 80,
    hop_length: int = 256,
    win_length: int = 1024,
    sample_rate: int = 22050,
    mel_fmin: float = 0.0,
    mel_fmax: float | None = None,
) -> torch.Tensor:
    """Differentiable speaker consistency loss via mel spectrogram statistics.

    Compares per-band mean and standard-deviation of the mel spectrograms of
    generated audio (``y_hat``) and real audio (``y``) from the **same
    speaker**.  This captures speaker-specific spectral characteristics such as
    formant structure and spectral tilt without requiring a separate speaker
    encoder, and -- crucially -- the entire computation is differentiable so
    gradients flow back through the generator.

    Parameters
    ----------
    y_hat : Tensor [B, 1, T]
        Generated waveform (in the computation graph).
    y : Tensor [B, 1, T]
        Ground-truth waveform from the same speaker (detached).

    Returns
    -------
    loss : scalar Tensor
        L1 distance between per-band (mean, std) statistics.
    """
    # Squeeze to [B, T]
    if y_hat.dim() == 3:
        y_hat = y_hat.squeeze(1)
    if y.dim() == 3:
        y = y.squeeze(1)

    window = torch.hann_window(win_length, device=y_hat.device, dtype=y_hat.dtype)

    mel_basis = _get_mel_basis(
        n_fft=n_fft,
        n_mels=n_mels,
        sample_rate=sample_rate,
        fmin=mel_fmin,
        fmax=mel_fmax,
        device=y_hat.device,
        dtype=y_hat.dtype,
    )

    def _to_mel(wav: torch.Tensor) -> torch.Tensor:
        """wav [B, T] -> log-mel [B, n_mels, frames]"""
        pad = (n_fft - hop_length) // 2
        wav = torch.nn.functional.pad(wav, (pad, pad), mode="reflect")
        stft = torch.stft(
            wav,
            n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=False,
            return_complex=True,
        )
        mag = stft.abs().clamp(min=1e-5)
        mel = torch.matmul(mel_basis.to(mag.dtype), mag)
        log_mel = torch.log(mel.clamp(min=1e-5))
        return log_mel

    mel_hat = _to_mel(y_hat)
    mel_real = _to_mel(y.detach())

    mean_hat = mel_hat.mean(dim=-1)
    std_hat = mel_hat.std(dim=-1) + 1e-6
    mean_real = mel_real.mean(dim=-1)
    std_real = mel_real.std(dim=-1) + 1e-6

    loss = F.l1_loss(mean_hat, mean_real) + F.l1_loss(std_hat, std_real)
    return loss


# ---------------------------------------------------------------------------
# Round 7 (flatness collapse) additions — 2026-10-30.
# ---------------------------------------------------------------------------


def flatness_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    energy_floor: float = 1e-3,
) -> torch.Tensor:
    """Per-frame log-spectral-flatness gap between generated and target audio.

    log-flatness = mean(log power) - log(mean power) per STFT frame
    (lower = more tonal; higher = more noise).  L1 over active frames.
    Directly trains the metric the battery gate uses, so the model cannot
    "cheat" the gate by deleting noise components.

    y_hat: [B, 1, T] generated (in graph); y: [B, 1, T] target (detached).
    """
    if y_hat.dim() == 3:
        y_hat = y_hat.squeeze(1)
    if y.dim() == 3:
        y = y.squeeze(1)

    window = torch.hann_window(win_length, device=y_hat.device, dtype=y_hat.dtype)

    def _log_flat(wav: torch.Tensor) -> torch.Tensor:
        pad = (n_fft - hop_length) // 2
        wav = F.pad(wav, (pad, pad), mode="reflect")
        stft = torch.stft(
            wav,
            n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=False,
            return_complex=True,
        )
        power = stft.abs().square() + 1e-12  # [B, F, T]
        log_power = torch.log(power)
        return log_power.mean(dim=1) - torch.log(power.mean(dim=1))  # [B, T]

    lf_hat = _log_flat(y_hat)
    lf_real = _log_flat(y.detach())

    # Active-frame mask from TARGET energy (silence has no meaningful flatness)
    pad = (n_fft - hop_length) // 2
    yp = F.pad(y.detach(), (pad, pad), mode="reflect")
    stft_r = torch.stft(
        yp,
        n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=False,
        return_complex=True,
    )
    frame_rms = stft_r.abs().square().mean(dim=1).sqrt()  # [B, T]
    mask = (frame_rms > energy_floor).float()

    diff = (lf_hat - lf_real).abs() * mask
    denom = mask.sum() + 1.0
    return diff.sum() / denom


def noise_weighted_mel_loss(
    y_mel: torch.Tensor,
    y_hat_mel: torch.Tensor,
    y: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    sample_rate: int = 22050,
    mel_fmin: float = 0.0,
    mel_fmax: float | None = None,
    floor: float = 0.05,
    cap: float = 4.0,
) -> torch.Tensor:
    """Round 7 E3: per-frame L1 mel loss weighted by the TARGET frame's noise.

    Frames where the target carries breath/consonant turbulence (high flatness)
    get up to `cap`x weight; purely tonal frames get `floor`x.  Forces the
    generator to spend capacity reproducing edge transients instead of
    averaging them away.

    y_mel / y_hat_mel: [B, n_mels, T] (the sliced segments used in training_step_g).
    y: [B, 1, T_slice] the SLICED target waveform the mels came from
       (segment_size samples) — needed only for flatness weighting.
    """
    if y.dim() == 3:
        y = y.squeeze(1)

    window = torch.hann_window(win_length, device=y.device, dtype=y.dtype)

    def _frame_flatness(wav: torch.Tensor) -> torch.Tensor:
        pad = (n_fft - hop_length) // 2
        wav = F.pad(wav, (pad, pad), mode="reflect")
        stft = torch.stft(
            wav,
            n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=False,
            return_complex=True,
        )
        power = stft.abs().square() + 1e-12
        log_power = torch.log(power)
        return log_power.mean(dim=1) - torch.log(power.mean(dim=1))  # [B, T]

    lf = _frame_flatness(y.detach())  # [B, T]
    # Normalize weights to [floor, cap] so overall loss scale stays comparable
    lf_min = lf.min(dim=1, keepdim=True).values
    lf_max = lf.max(dim=1, keepdim=True).values
    span = (lf_max - lf_min).clamp(min=0.5)  # avoid div-by-zero on tonal-only
    w = (lf - lf_min) / span  # [0, 1]
    w = floor + (cap - floor) * w  # [floor, cap], shape [B, T]

    diff = (y_mel - y_hat_mel).abs()  # [B, n_mels, T]
    # mel frames == stft frames (same hop); guard against off-by-one
    t = min(diff.shape[-1], w.shape[-1])
    num = (diff[..., :t] * w[:, None, :t]).sum()
    den = w[:, :t].sum() * diff.shape[1] + 1.0
    return num / den


# ---------------------------------------------------------------------------
# Round 10 (frame-rate buzz) addition — 2026-11-12.
# ---------------------------------------------------------------------------


def comb_loss(
    y_hat: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 256,
    win_length: int = 2048,
    sample_rate: int = 22050,
    f_lo: float = 2000.0,
    f_hi: float = 10500.0,
    # Round 11: margin lowered 1.0 -> 0.5 dB.  Round 10 at margin 1.0 got
    # the gap 4.79 -> 3.09 dB (-35%, 15/15 improved) but the term self-
    # decayed below the 1 dB margin before reaching the <= 2 dB gate.
    # Halving the margin keeps the term active on milder frames.
    margin_db: float = 0.5,
    energy_floor: float = 1e-3,
) -> torch.Tensor:
    """Round 10: penalize the sr/hop (86.13 Hz) spectral comb in the vocoder.

    The round-9 voice carries a deterministic 256-sample frame pattern
    (see meeting_docs/2026-11-12_Round9_static_analysis_and_Round10_fix_plan.md):
    power sits on the k*86.13 Hz grid, ~4-7 dB above the off-grid bins,
    2-10.5 kHz, on EVERY frame (all) and up to ~9 dB in pauses (quiet).
    Recordings measure ~0.2 dB.  This loss is exactly the battery's
    "all-frames gap" metric (buzz_score.measure), so training optimizes
    what the gate measures: the model cannot cheat the gate.

    Per-frame gap (dB) = mean power on grid bins (k*8) minus mean power
    halfway between grid lines (k*8+4); penalize gap above margin_db,
    masked to active GENERATED frames (the pause residual is the audibility
    core, so the mask must be the generated signal, not the target).

    y_hat: [B, 1, T] generated (in graph).
    """
    if y_hat.dim() == 3:
        y_hat = y_hat.squeeze(1)  # [B, T]

    window = torch.hann_window(win_length, device=y_hat.device, dtype=y_hat.dtype)
    pad = (n_fft - hop_length) // 2
    wav = F.pad(y_hat, (pad, pad), mode="reflect")
    stft = torch.stft(
        wav,
        n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=False,
        return_complex=True,
    )
    power = stft.abs().square() + 1e-12  # [B, F, Tf]

    # grid bins: sr/256 = 86.13 Hz; bin width sr/2048 = 86.13/8 -> every 8th bin
    bin_hz = sample_rate / n_fft
    k0 = ((int(f_lo / bin_hz) + 7) // 8) * 8
    k1 = (int(f_hi / bin_hz) // 8) * 8
    on = power[:, k0:k1 + 1:8, :]
    off = power[:, k0 + 4:k1 + 1:8, :]
    gap = 10.0 * torch.log10(on.mean(dim=1) + 1e-20) - 10.0 * torch.log10(
        off.mean(dim=1) + 1e-20
    )  # [B, Tf] dB
    gap = torch.clamp(gap - margin_db, min=0.0)

    frame_rms = stft.abs().square().mean(dim=1).sqrt()  # [B, Tf]
    mask = (frame_rms > energy_floor).float()
    denom = mask.sum() + 1.0
    return (gap * mask).sum() / denom


# ---------------------------------------------------------------------------
# Round 11 (pitch drift) addition — 2026-11-16.
# ---------------------------------------------------------------------------


def f0_loss(
    y_hat: torch.Tensor,
    sample_rate: int = 22050,
    hop_length: int = 256,
    f0_center: float = 215.0,
    f0_band_st: float = 0.8,
    f0_min: float = 50.0,
    f0_max: float = 550.0,
    # calibrated 2026-11-16: clean tones measure 0.67-0.85 max-bin
    # probability, white noise 0.0-0.25 -> 0.5 separates voiced frames
    periodicity_floor: float = 0.5,
    energy_floor: float = 1e-3,
    # tiny + small batches: CREPE full OOM'd the 24 GB A10G at batch 8.
    crepe_model: str = "tiny",
    crepe_batch: int = 64,
) -> torch.Tensor:
    """Round 11: penalize the MEAN F0 of generated audio outside the
    recordings' band (f0_center +/- f0_band_st semitones).

    The "light voice" complaint is a trained-in pitch drift: renders
    average ~238 Hz vs the recordings' median ~215 Hz (per-sentence
    recordings span 188-252 Hz, r10 renders 220-253).  The mel/adv losses
    never told the model anything about pitch, so the drift is invisible
    to them.  This term estimates F0 on the GENERATED segment with CREPE
    and penalizes the mean deviation beyond the band, in semitones:

    Calibration note (2026-11-16, measured on the r10 ear-test pairs):
    this loss only ever sees GENERATED audio, so the target is calibrated
    in crepe-on-render units.  The decode below reads r10 renders at
    ~246 Hz median vs the battery autocorrelation's ~241 Hz (+5 Hz offset
    on clean vocoder audio; crepe is exact on clean tones, 238 -> 238).
    Recording files read ~258 Hz in crepe units (crepe locks high on this
    voice's raw recordings - the battery and the ears both say renders
    are the higher ones, so crepe misreads the RECORDINGS specifically),
    but recordings never pass through this loss.  f0_center = 215 in
    crepe units therefore lands renders at ~210-215 Hz in the battery's
    units - inside the gate's 205-225 Hz band.

        dev_st = 12 * log2(mean_f0 / f0_center)
        loss   = clamp(|dev_st| - f0_band_st, min=0)

    Mean over voiced frames only, so the intonation CONTOUR is preserved;
    only the overall level of the voice is pulled toward the recordings.
    f0_band_st = 0.8 st is approx +/-10 Hz at 215 Hz - the ear gate's band.
    The term self-decays once the mean enters the band, so it cannot
    over-correct (same philosophy as comb_loss).

    ``torchcrepe.predict()`` detaches (its viterbi postprocess breaks
    autograd), so this replicates the torchcrepe pipeline WITHOUT the
    no_grad: same preprocess (16 kHz resample via interpolate, framing,
    mean-centre, per-frame std normalize), same frozen model in eval
    mode, but a differentiable decode - the sigmoid-weighted mean of the
    pitch bins.  Gradients flow through CREPE into ``y_hat`` only; the
    CREPE weights are never updated.

    y_hat: [B, 1, T] generated (in graph).  Requires torchcrepe
    (``pip install torchcrepe``), imported lazily so the rest of the
    module loads without it.
    """
    import torchcrepe  # noqa: PLC0415 — optional dependency

    if y_hat.dim() == 3:
        y_hat = y_hat.squeeze(1)  # [B, T]

    # CREPE locks best on >= ~1 s of audio; training segments are 16384
    # samples (0.74 s).  Reflect-pad to 2 s so the estimator sees a stable
    # window; the pad is symmetric so it biases the mean toward the
    # segment's own pitch rather than a foreign one.
    min_len = int(2.0 * sample_rate)
    total = torch.zeros((), device=y_hat.device, dtype=y_hat.dtype)
    voiced_utts = 0

    # Load the CREPE model once (first call downloads the weights), then
    # freeze it in eval mode: gradients pass THROUGH it, never update it.
    if not hasattr(f0_loss, "_crepe_ready"):
        dummy = torch.zeros(1, torchcrepe.WINDOW_SIZE, device=y_hat.device)
        torchcrepe.infer(dummy, model=crepe_model, device=y_hat.device,
                         embed=False)
        f0_loss._crepe_ready = True
    crepe = torchcrepe.infer.model
    crepe.eval()
    if not getattr(crepe, "_r11_frozen", False):
        for p in crepe.parameters():
            p.requires_grad_(False)
        crepe._r11_frozen = True

    # Bin-centre weights in cents and the valid bin mask, cached once
    if not hasattr(f0_loss, "_cents"):
        f0_loss._cents = torchcrepe.convert.bins_to_cents(
            torch.arange(torchcrepe.PITCH_BINS))
    if not hasattr(f0_loss, "_keep_bins"):
        bin_freqs = torchcrepe.convert.bins_to_frequency(
            torch.arange(torchcrepe.PITCH_BINS))
        f0_loss._keep_bins = (bin_freqs >= f0_min) & (bin_freqs <= f0_max)
    cents_w = f0_loss._cents.to(y_hat.device)[None, :, None]
    keep_bins = f0_loss._keep_bins.to(y_hat.device)[None, :, None]

    for b in range(y_hat.shape[0]):
        audio = y_hat[b]  # [T]
        if audio.shape[0] < min_len:
            # torch reflect-pad needs >= 2D input and pad < length, so
            # chain reflections to cover the full 2 s.  Each reflect is
            # continuous at the seam, so the result is click-free and
            # keeps the segment's own pitch (the pad is symmetric).
            audio = audio[None, None]
            while audio.shape[-1] < min_len:
                chunk = max(1, min(audio.shape[-1] - 1,
                                   min_len - audio.shape[-1]))
                audio = torch.nn.functional.pad(audio, (0, chunk),
                                                mode="reflect")
            audio = audio[0, 0]

        # torchcrepe.preprocess, differentiable: 16 kHz resample (their
        # resampy path is numpy), zero-pad half a window each side, frame
        # with F.unfold, mean-centre and per-frame std normalize.
        x = audio[None, None]  # [1, 1, T]
        if sample_rate != torchcrepe.SAMPLE_RATE:
            x = torch.nn.functional.interpolate(
                x,
                scale_factor=torchcrepe.SAMPLE_RATE / sample_rate,
                mode="linear",
                align_corners=False,
            )
            hop = int(hop_length * torchcrepe.SAMPLE_RATE / sample_rate)
        else:
            hop = hop_length
        x = torch.nn.functional.pad(
            x, (torchcrepe.WINDOW_SIZE // 2, torchcrepe.WINDOW_SIZE // 2))
        # tensor.unfold (not F.unfold, which needs 4D): [1, 1, Tf, W]
        frames = x.unfold(2, torchcrepe.WINDOW_SIZE, hop)
        frames = frames.reshape(-1, torchcrepe.WINDOW_SIZE)
        frames = frames - frames.mean(dim=1, keepdim=True)
        frames = frames / torch.max(
            torch.tensor(1e-10, device=frames.device),
            frames.std(dim=1, keepdim=True),
        )

        # Model forward in batches, same as torchcrepe.predict
        logits_list = []
        for i in range(0, frames.shape[0], crepe_batch):
            logits_list.append(torchcrepe.infer(
                frames[i : i + crepe_batch],
                model=crepe_model,
                device=y_hat.device,
                embed=False,
            ))
        logits = torch.cat(logits_list, 0)          # [Tf, 360]
        # out-of-range bins -> -inf (like torchcrepe.postprocess)
        logits = logits.masked_fill(~keep_bins[0, :, 0], -float("inf"))
        logits = logits[None].transpose(1, 2)       # [1, 360, Tf]
        # decode like torchcrepe.decode.weighted_argmax, but
        # differentiable: keep only the +/-4-bin window around each
        # frame's argmax (the window indices are detached - selection
        # only), then sigmoid-weighted mean of the cents.  Without the
        # window, the soft mean of the 360-bin background drags every
        # frame toward the band centre.
        bins = logits.argmax(dim=1)                 # [1, Tf]
        start = torch.clamp(bins - 4, min=0)
        end = torch.clamp(bins + 5, max=torchcrepe.PITCH_BINS)
        bin_idx = torch.arange(torchcrepe.PITCH_BINS, device=logits.device)
        win = (bin_idx[None, :, None] >= start) & (bin_idx[None, :, None] < end)
        logits = logits.masked_fill(~win, -float("inf"))
        probs = torch.sigmoid(logits)
        f0 = torchcrepe.convert.cents_to_frequency(
            (cents_w * probs).sum(dim=1) / probs.sum(dim=1)
        ).squeeze(0)                                 # [Tf]
        periodicity = logits.max(dim=1).values.squeeze(0)  # [Tf]

        # Per-hop RMS so silence frames (where CREPE's periodicity is
        # unreliable) cannot vote on the mean.  The mask itself is
        # detached - only the SELECTED f0 values carry gradient.
        rms = torch.sqrt(
            torch.nn.functional.avg_pool1d(
                audio.abs().square()[None], kernel_size=hop_length,
                stride=hop_length
            ).squeeze(0)
        )
        t = min(f0.shape[0], rms.shape[0])
        mask = (
            (periodicity[:t].detach() > periodicity_floor)
            & (rms[:t].detach() > energy_floor)
            & (f0[:t].detach() > 0)
        )
        if mask.sum() < 8:
            continue  # too little voiced audio in this segment
        mean_f0 = f0[:t][mask].mean()
        dev_st = 12.0 * torch.log2(mean_f0 / f0_center)
        total = total + torch.clamp(dev_st.abs() - f0_band_st, min=0.0)
        voiced_utts += 1

    if voiced_utts == 0:
        return total  # 0 — nothing voiced to measure
    return total / voiced_utts

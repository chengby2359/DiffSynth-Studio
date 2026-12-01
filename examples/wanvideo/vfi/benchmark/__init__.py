"""
Public Dataset Evaluation & Benchmarking Suite for Generative Video Frame Interpolation (VFI).

Supports:
  - Dual spatial protocols (`resize_crop_480p` and `native_pad`)
  - Sequence-centric (`DAVIS-Seq`, `SNU-FILM-Entire`, `X-Test`, `OpenVidHD-Val`) & Pairwise (`SNU-FILM 4-Splits`) tracks
  - 100% pure-offline metric evaluation (`PSNR`, `SSIM`, `BoundaryJump`, `LPIPS`, `FloLPIPS`, `FID`, `FVD`)
  - Native DiffSynth models (`Wan2.1-VFI-1.3B`, `Wan2.1-VAE Oracle`, `Wan2.1-Fun-1.3B-InP`) and external SOTA adapters
    (`RIFE`, `GIMM-VFI`, `BiM-VFI`, `EDEN`, `LDF-VFI`, `LDMVFI`)
"""

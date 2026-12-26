# OCR Research Synthesis (Training-Free Analytical & Modern Deep Learning)

1. **Classical & Analytical Features**:
   - **Gabor Quadrature Energy**: $E = \sqrt{g_{\psi=0}^2 + g_{\psi=\pi/2}^2}$ provides sub-pixel shift tolerance.
   - **Sauvola Local Thresholding**: $T(x,y) = \mu(x,y)[1 + k(\sigma(x,y)/R - 1)]$ via 2D integral images handles shadows/gradients.
   - **Analytical Slant/Deskew**: Foreground covariance $\theta = \frac{1}{2}\arctan2(2\mu_{11}, \mu_{20}-\mu_{02})$.
   - **PhotoOCR (Bissacco et al., ICCV 2013) & Mishra et al. (BMVC 2012)**: Over-segmentation lattice + DP/Viterbi beam search + character 3/4-gram priors pushed pre-deep-learning IIIT5K from 14.6% to 44.3%.
   - **Closed-Form Readout**: Tikhonov/Ridge Gram-LDA $(P P^\top + \lambda I)^{-1} P$ and OPIUM recursive pseudoinverse.

2. **Modern 1M–4M Parameter Learned Architectures (for RTX 3050 GPU Phase)**:
   - **Gabor-initialized Depthwise-CNN / Tiny-SVTR + BiGRU + CTC** (~1.5M–2.5M params): Segmentation-free sequence modeling that collapses height $H \to 1$ while preserving horizontal resolution $W/4$, eliminating character cutting errors and reaching high IIIT5K word accuracy.

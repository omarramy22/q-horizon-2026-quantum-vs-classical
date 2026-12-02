# Q//Horizon 2026 — Before you train: predicting when a quantum classifier can help

Quantum classifiers (8 kernel circuits + 1 trained variational circuit, ≤ 8 qubits) vs 5 tuned classical models, on identical splits, with a shared tuning budget, plus pre-training diagnostics tested against actual outcomes.

## Run
```
pip install numpy scipy scikit-learn pandas matplotlib joblib qiskit
# qiskit: only for tests/test_sim.py. Tested with Python 3.13, qiskit 2.3, scikit-learn 1.8
python tests/test_sim.py        # simulator == Qiskit; closed-form "classical twins" == quantum kernels
python run_all.py --quick       # smoke test, about 13 min on 12 cores (timed in a clean copy)
python run_all.py               # full run, about 35 min on 12 cores (measured: 1136 s main stages + 787 s VQC/noise; fewer cores take longer; select stages with --stages main,controls,lc,shots,conc,diag,vqc,noise); writes results/*.csv, results/summary.md, figs/*.png
```
All seeds are fixed (CV splits `random_state=0`, controls seeded), so results reproduce.

## Data (all public, bundled with scikit-learn — no downloads)
- Breast Cancer Wisconsin (Diagnostic), UCI ML Repository (569 × 30).
- Optical Recognition of Handwritten Digits, UCI (sklearn `load_digits`), classes 3 vs 5.
- Controls (synthetic, labelled as such): `synth_q` — labels from a random observable on the ZZ(reps=2, linear) feature map (positive control: can the pipeline see a quantum win when one exists?); `breast_null` — shuffled labels (every model must sit at chance).

## Method (summary)
- **Simulator** (`sim.py`): numpy statevector; verified against Qiskit `Statevector` (`tests/test_sim.py`).
- **Quantum models** (`core.py: QSPECS`): fidelity-kernel SVM with angle, re-uploading (+CZ), ZZ (Havlíček 2019; reps 1/2, entanglement none/linear/full), amplitude encodings, and Huang-et-al. projected kernel. Bandwidth (data scale) is tuned.
- **Variational circuit** (`vqc.py`): data re-uploading VQC trained with Adam through a torch statevector simulator (12 configs: depth x entanglement x input scale).
- **Noise** (`noise.py`): kernels evaluated as noisy circuits in Qiskit Aer (depolarizing error on every gate), 100 points / 4 qubits.
- **Classical models**: logistic regression, linear SVM, RBF-SVM, random forest, MLP.
- **Fairness**: same repeated stratified 5-fold splits; preprocessing (scaler, PCA) fit on the train rows only; same n features for every model; **12 hyper-parameter configs per model**, chosen by inner 3-fold CV; Nadeau–Bengio corrected resampled t-test with Holm correction within each table. (Known simplification: PCA is fit on the outer-train rows, not re-fit inside each inner fold; it affects all models equally.)
- **Diagnostics** (computed on training data only, before looking at test data): off-diagonal kernel variance (concentration), geometric difference g(K_C‖K_Q) (Huang et al. 2021, App. F, eq. F19; λ fixed at 1e-2, the paper's training-error bound is not implemented), kernel-target alignment. Spearman correlation with the quantum-minus-best-classical accuracy gap.

## Credits and AI use
Ideas/definitions: Havlíček et al. 2019; Huang et al. 2021 (arXiv:2011.01938); Thanasilp et al. 2024 (arXiv:2208.11060); Bowles, Ahmed & Schuld 2024 (arXiv:2403.07059); Schuld, Sweke & Meyer 2021 (arXiv:2008.08605); Nadeau & Bengio 2003. All code here was written for this project; no third-party code was copied (scikit-learn, NumPy, Qiskit used as libraries).
Team: Omar Khalil, Abdelrahman Elhelw, Yahia Elhodeiby, Nour Emam.
AI use: an AI language-model assistant was used to help plan the study, draft the simulator, experiment code, tests and README, and to help draft the report; the team reviewed and ran the code and checked the results.

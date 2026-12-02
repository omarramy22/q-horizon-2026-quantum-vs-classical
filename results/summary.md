
## breast_cancer, n=4 features/qubits (best classical: C-rbf)
```
       model  mean   std  diff_vs_best_classical  p_corrected  p_holm
     Q-angle 0.957 0.024                   0.001        0.869   1.000
       C-rbf 0.956 0.029                   0.000          NaN     NaN
    C-linsvm 0.955 0.026                  -0.001        0.796   1.000
 Q-reup2-lin 0.954 0.029                  -0.002        0.650   1.000
    C-logreg 0.954 0.024                  -0.002        0.729   1.000
       C-mlp 0.952 0.026                  -0.004        0.628   1.000
  Q-zz1-none 0.952 0.027                  -0.004        0.383   1.000
        C-rf 0.946 0.020                  -0.010        0.325   1.000
   Q-zz1-lin 0.945 0.019                  -0.011        0.327   1.000
   Q-zz2-lin 0.926 0.021                  -0.030        0.099   0.888
  Q-zz2-full 0.907 0.021                  -0.049        0.029   0.294
Q-proj-reup2 0.785 0.043                  -0.171        0.000   0.002
       Q-amp 0.644 0.035                  -0.312        0.000   0.000
```

## breast_cancer, n=6 features/qubits (best classical: C-linsvm)
```
       model  mean   std  diff_vs_best_classical  p_corrected  p_holm
    C-linsvm 0.970 0.020                   0.000          NaN     NaN
    C-logreg 0.968 0.020                  -0.001        0.444   0.937
       C-mlp 0.963 0.018                  -0.007        0.234   0.937
  Q-zz1-none 0.955 0.026                  -0.014        0.155   0.930
       C-rbf 0.955 0.016                  -0.014        0.286   0.937
     Q-angle 0.954 0.023                  -0.016        0.179   0.930
 Q-reup2-lin 0.951 0.033                  -0.019        0.328   0.937
        C-rf 0.944 0.026                  -0.025        0.053   0.371
   Q-zz1-lin 0.929 0.021                  -0.041        0.004   0.034
   Q-zz2-lin 0.898 0.028                  -0.072        0.002   0.015
  Q-zz2-full 0.863 0.038                  -0.107        0.000   0.004
Q-proj-reup2 0.771 0.036                  -0.198        0.000   0.000
       Q-amp 0.730 0.038                  -0.240        0.000   0.000
```

## breast_cancer, n=8 features/qubits (best classical: C-logreg)
```
       model  mean   std  diff_vs_best_classical  p_corrected  p_holm
    C-logreg 0.971 0.016                   0.000          NaN     NaN
    C-linsvm 0.966 0.024                  -0.004        0.477   1.000
       C-mlp 0.966 0.020                  -0.005        0.651   1.000
     Q-angle 0.964 0.019                  -0.007        0.354   1.000
       C-rbf 0.963 0.018                  -0.008        0.276   1.000
 Q-reup2-lin 0.961 0.018                  -0.010        0.141   0.846
  Q-zz1-none 0.958 0.022                  -0.012        0.149   0.846
        C-rf 0.943 0.021                  -0.027        0.018   0.127
   Q-zz1-lin 0.909 0.019                  -0.061        0.003   0.027
   Q-zz2-lin 0.888 0.030                  -0.082        0.003   0.027
  Q-zz2-full 0.785 0.039                  -0.186        0.000   0.000
Q-proj-reup2 0.738 0.034                  -0.232        0.000   0.000
       Q-amp 0.724 0.048                  -0.247        0.000   0.000
```

## digits35, n=4 features/qubits (best classical: C-rbf)
```
       model  mean   std  diff_vs_best_classical  p_corrected  p_holm
       C-rbf 0.981 0.018                   0.000          NaN     NaN
 Q-reup2-lin 0.979 0.016                  -0.001        0.852     1.0
    C-linsvm 0.978 0.012                  -0.003        0.745     1.0
    C-logreg 0.978 0.012                  -0.003        0.745     1.0
     Q-angle 0.977 0.015                  -0.004        0.554     1.0
  Q-zz1-none 0.977 0.011                  -0.004        0.605     1.0
       C-mlp 0.975 0.017                  -0.005        0.443     1.0
   Q-zz1-lin 0.974 0.014                  -0.007        0.444     1.0
        C-rf 0.973 0.023                  -0.008        0.551     1.0
   Q-zz2-lin 0.970 0.012                  -0.011        0.261     1.0
  Q-zz2-full 0.966 0.022                  -0.015        0.326     1.0
Q-proj-reup2 0.814 0.039                  -0.167        0.000     0.0
       Q-amp 0.708 0.055                  -0.273        0.000     0.0
```

## digits35, n=6 features/qubits (best classical: C-mlp)
```
       model  mean   std  diff_vs_best_classical  p_corrected  p_holm
       C-mlp 0.989 0.013                   0.000          NaN     NaN
 Q-reup2-lin 0.989 0.013                  -0.000        0.996   1.000
       C-rbf 0.988 0.014                  -0.001        0.830   1.000
     Q-angle 0.988 0.012                  -0.001        0.764   1.000
  Q-zz1-none 0.986 0.013                  -0.003        0.675   1.000
    C-linsvm 0.982 0.015                  -0.007        0.409   1.000
    C-logreg 0.982 0.015                  -0.007        0.409   1.000
   Q-zz1-lin 0.982 0.011                  -0.007        0.488   1.000
        C-rf 0.978 0.023                  -0.011        0.425   1.000
   Q-zz2-lin 0.973 0.016                  -0.016        0.183   1.000
  Q-zz2-full 0.933 0.025                  -0.056        0.002   0.017
       Q-amp 0.811 0.031                  -0.178        0.000   0.000
Q-proj-reup2 0.795 0.049                  -0.195        0.000   0.001
```

## digits35, n=8 features/qubits (best classical: C-mlp)
```
       model  mean   std  diff_vs_best_classical  p_corrected  p_holm
     Q-angle 0.992 0.010                   0.001        0.606   1.000
       C-mlp 0.990 0.011                   0.000          NaN     NaN
       C-rbf 0.988 0.012                  -0.003        0.678   1.000
 Q-reup2-lin 0.986 0.011                  -0.004        0.468   1.000
    C-linsvm 0.986 0.011                  -0.004        0.550   1.000
  Q-zz1-none 0.986 0.013                  -0.004        0.599   1.000
        C-rf 0.985 0.012                  -0.005        0.549   1.000
    C-logreg 0.985 0.012                  -0.006        0.499   1.000
   Q-zz1-lin 0.979 0.017                  -0.011        0.404   1.000
   Q-zz2-lin 0.973 0.018                  -0.018        0.212   1.000
  Q-zz2-full 0.904 0.043                  -0.086        0.004   0.042
       Q-amp 0.896 0.035                  -0.095        0.001   0.009
Q-proj-reup2 0.810 0.057                  -0.181        0.000   0.004
```

## digits35, 64 raw pixels -> 6 qubits (amplitude) (best classical: C-linsvm)
```
   model  mean   std  diff_vs_best_classical  p_corrected  p_holm
C-linsvm 0.993 0.010                   0.000          NaN     NaN
C-logreg 0.993 0.010                  -0.000        0.992   1.000
   C-mlp 0.993 0.007                  -0.000        0.995   1.000
   C-rbf 0.993 0.007                  -0.000        0.996   1.000
    C-rf 0.988 0.010                  -0.006        0.436   1.000
   Q-amp 0.964 0.018                  -0.029        0.052   0.259
```

## POSITIVE control: synthetic labels from the ZZ(reps=2,linear) map, n=4 (best classical: C-rf)
```
       model  mean   std  diff_vs_best_classical  p_corrected  p_holm
   Q-zz2-lin 0.829 0.037                   0.272        0.000   0.000
   Q-zz1-lin 0.664 0.034                   0.107        0.001   0.005
        C-rf 0.557 0.023                   0.000          NaN     NaN
Q-proj-reup2 0.546 0.026                  -0.012        0.573   0.573
       C-rbf 0.519 0.029                  -0.039        0.062   0.216
  Q-zz1-none 0.511 0.047                  -0.046        0.100   0.216
     Q-angle 0.503 0.039                  -0.054        0.038   0.216
 Q-reup2-lin 0.503 0.039                  -0.055        0.036   0.216
  Q-zz2-full 0.499 0.033                  -0.058        0.041   0.216
       C-mlp 0.497 0.043                  -0.060        0.020   0.143
    C-logreg 0.477 0.024                  -0.080        0.000   0.001
    C-linsvm 0.475 0.038                  -0.082        0.004   0.029
```

## NULL control: shuffled labels (all should be ~0.5 balanced accuracy)
```
    model  mean   std  diff_vs_best_classical  p_corrected  p_holm
 C-logreg 0.511 0.020                   0.000          NaN     NaN
 C-linsvm 0.510 0.018                  -0.001        0.829     1.0
     C-rf 0.503 0.015                  -0.009        0.660     1.0
    C-mlp 0.502 0.017                  -0.009        0.545     1.0
    C-rbf 0.501 0.018                  -0.010        0.528     1.0
  Q-angle 0.492 0.020                  -0.019        0.281     1.0
Q-zz1-lin 0.489 0.038                  -0.022        0.348     1.0
```

## Learning curves (n=6): see figs/learning_curves.png, results/learning_curve.csv

## Finite shots (breast cancer, n=6; shots=0 means exact)
```
    model  shots  mean   std
  Q-angle      0 0.956 0.029
  Q-angle     64 0.946 0.026
  Q-angle    256 0.950 0.022
  Q-angle   1024 0.958 0.023
  Q-angle   4096 0.953 0.023
Q-zz1-lin      0 0.927 0.025
Q-zz1-lin     64 0.913 0.027
Q-zz1-lin    256 0.922 0.027
Q-zz1-lin   1024 0.920 0.015
Q-zz1-lin   4096 0.920 0.021
```

## Kernel concentration vs qubits: see figs/concentration.png

## Spearman rho: pre-training diagnostic vs outcome (gap = quantum bacc - best classical bacc, same split)
```
       subset diagnostic  rho_vs_gap  p_gap  rho_vs_abs_acc    N
          all      g_geo      -0.575    0.0          -0.562 1680
          all   log_conc       0.643    0.0           0.626 1680
          all        kta       0.446    0.0           0.428 1680
breast_cancer      g_geo      -0.566    0.0          -0.575  840
breast_cancer   log_conc       0.675    0.0           0.672  840
breast_cancer        kta       0.611    0.0           0.616  840
     digits35      g_geo      -0.575    0.0          -0.579  840
     digits35   log_conc       0.632    0.0           0.620  840
     digits35        kta       0.336    0.0           0.337  840
```

## Within-circuit Spearman rho (median over dataset/n/circuit groups; removes between-circuit effects)
```
diagnostic  median    min   max  count
     g_geo  -0.150 -0.785 0.889     42
       kta   0.173 -0.428 0.931     42
  log_conc   0.618 -0.234 0.939     42
```

Done in 1136s

## VQC (trained, 12 configs: depth x entanglement x input scale), breast_cancer, n=6 qubits (best classical: C-linsvm)
```
   model  mean   std  diff_vs_best_classical  p_corrected  p_holm
C-linsvm 0.970 0.020                   0.000          NaN     NaN
C-logreg 0.968 0.020                  -0.001        0.444   0.703
   C-mlp 0.963 0.018                  -0.007        0.234   0.703
   C-rbf 0.955 0.016                  -0.014        0.286   0.703
    C-rf 0.944 0.026                  -0.025        0.053   0.212
   Q-vqc 0.923 0.025                  -0.046        0.006   0.032
```

## VQC (trained, 12 configs: depth x entanglement x input scale), digits35, n=6 qubits (best classical: C-mlp)
```
   model  mean   std  diff_vs_best_classical  p_corrected  p_holm
   C-mlp 0.989 0.013                   0.000          NaN     NaN
   C-rbf 0.988 0.014                  -0.001        0.830   1.000
C-logreg 0.982 0.015                  -0.007        0.409   1.000
C-linsvm 0.982 0.015                  -0.007        0.409   1.000
    C-rf 0.978 0.023                  -0.011        0.425   1.000
   Q-vqc 0.967 0.023                  -0.022        0.187   0.936
```

VQC chosen configs (mode): {'breast_cancer': 'L=3,linear,g=1.0', 'digits35': 'L=3,linear,g=0.5'}

## Hardware noise (Aer, depolarizing; breast cancer subset N=100, n=4 qubits; err = 1q/2q gate error)
```
circuit  err_1q  err_2q  bacc   std  kernel_var  kernel_mean
  angle   0.000    0.00 0.952 0.036       0.045        0.632
  angle   0.001    0.01 0.952 0.036       0.045        0.630
  angle   0.005    0.05 0.952 0.036       0.043        0.621
zz1-lin   0.000    0.00 0.666 0.047       0.008        0.067
zz1-lin   0.001    0.01 0.663 0.047       0.007        0.066
zz1-lin   0.005    0.05 0.664 0.092       0.003        0.064
zz2-lin   0.000    0.00 0.581 0.076       0.007        0.078
zz2-lin   0.001    0.01 0.597 0.066       0.005        0.075
zz2-lin   0.005    0.05 0.537 0.099       0.001        0.069
```

Done in 787s

## Hardware noise (Aer, depolarizing; breast cancer subset N=100, n=4 qubits, data scale 0.1; err = 1q/2q gate error)
```
circuit  err_1q  err_2q  bacc   std  kernel_var  kernel_mean
  angle   0.000    0.00 0.961 0.041       0.000        0.980
  angle   0.001    0.01 0.961 0.041       0.000        0.976
  angle   0.005    0.05 0.961 0.041       0.000        0.961
zz1-lin   0.000    0.00 0.900 0.070       0.088        0.421
zz1-lin   0.001    0.01 0.900 0.062       0.070        0.382
zz1-lin   0.005    0.05 0.896 0.059       0.028        0.265
zz2-lin   0.000    0.00 0.837 0.072       0.072        0.348
zz2-lin   0.001    0.01 0.845 0.074       0.045        0.288
zz2-lin   0.005    0.05 0.845 0.068       0.008        0.152
```

Done in 59s

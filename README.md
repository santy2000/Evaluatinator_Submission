# 🎯 Evaluatinator - ML Competition Evaluator

Evaluate ML competition submissions with support for **PyTorch**, **XGBoost**, **scikit-learn**, and more.

## ✨ Features

- ✅ **PyTorch support** with automatic CPU fallback (CUDA calls converted to CPU)
- ✅ **Multiple datasets** (Func1, Func2, Func3)
- ✅ **All metrics**: Accuracy, Precision, Recall, F1, MSE, RMSE
- ✅ **PDF reports** with 3D visualizations
- ✅ **CSV summary** of all results
- ✅ **Handles filenames** with spaces and hyphens

## 📦 Installation

```bash
pip install -r requirements.txt
```

**Required packages:**
- numpy, pandas, matplotlib, seaborn
- scikit-learn, scipy
- reportlab (for PDFs)
- torch (for PyTorch submissions)
- xgboost, PyWavelets, scikit-image (optional, for some submissions)

## 📁 Folder Structure

```
evaluatinator_competition/
├── evaluator.py              # Main evaluator script
├── requirements.txt          # Dependencies
│
├── submissions/              # Student submissions + data
│   ├── Func1/
│   │   ├── train.csv         # Training data (x, y, z)
│   │   └── test.csv          # Test data (x, y only!)
│   ├── Func2/
│   │   ├── train.csv
│   │   └── test.csv
│   ├── Func3/
│   │   ├── train.csv
│   │   └── test.csv
│   ├── student1.py           # Submission files
│   ├── student2.py
│   └── reports/              # Generated reports
│
└── ground_truth/             # 🔐 SECRET - Don't share!
    ├── Func1/
    │   └── test_internal.csv # Contains answers (x, y, z)
    ├── Func2/
    │   └── test_internal.csv
    └── Func3/
        └── test_internal.csv
```

## 🚀 Usage

```bash
# Run evaluator
python evaluator.py

# Custom paths
python evaluator.py -f ./submissions -g ./ground_truth
```

## 📊 Output

### Console
```
📊 Func1 (sorted by MSE):
Rank  Submission                          Acc      F1          MSE        RMSE
----------------------------------------------------------------------------------
1     Nimesh_Vital                      0.9240  0.9208     0.005352    0.073159
2     Madhusraba_Uzma_Jawad             0.7520  0.6559     0.094314    0.307106
3     MuhammadZohaib                    0.7400  0.6294     0.168444    0.410541
```

### Files Generated
- `reports/report_<submission>_<dataset>.pdf` - Individual PDF reports
- `reports/summary.csv` - CSV with all results

## 📋 Supported Libraries

Student submissions can use:
- **numpy**, **pandas**
- **PyTorch** (torch, torch.nn, torch.optim)
- **scikit-learn** (all modules)
- **scipy**
- **xgboost**
- **PyWavelets** (pywt)
- **scikit-image** (skimage)

## ⚠️ Important Notes

1. **PyTorch CUDA calls are automatically converted to CPU**
   - `.cuda()` → `.cpu()`
   - `.to("cuda")` → `.to("cpu")`
   
2. **Timeout**: 5 minutes per submission (for neural network training)

3. **test.csv should NOT contain the z column** - only features!

4. **Keep ground_truth/ folder secure** - don't share with students

## 🔧 Troubleshooting

**"ModuleNotFoundError: No module named 'torch'"**
```bash
pip install torch
```

**"ModuleNotFoundError: No module named 'xgboost'"**
```bash
pip install xgboost
```

**"Timeout after 300s"**
- Submission is taking too long
- May need to reduce epochs in neural network

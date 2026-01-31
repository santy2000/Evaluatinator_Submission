#!/usr/bin/env python3
"""
Evaluatinator - ML Competition Evaluator
=========================================

Supports:
- PyTorch (automatic CPU fallback)
- scikit-learn, scipy, xgboost, pywt, skimage
- Multiple datasets
- Filenames with spaces/hyphens
- All metrics: Accuracy, Precision, Recall, F1, MSE, RMSE

Usage:
    python evaluator.py
    python evaluator.py -f ./submissions -g ./ground_truth
"""

import os
import sys
import ast
import argparse
import traceback
import multiprocessing
import tempfile
import shutil
import re
from pathlib import Path
from datetime import datetime
from typing import Tuple, Any, Optional, List
from dataclasses import dataclass
from collections import Counter
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    confusion_matrix,
)

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)


# =============================================================================
# CONFIGURATION
# =============================================================================

MAX_EXECUTION_TIME = 300  # 5 minutes for neural networks

SCRIPT_DIR = Path(__file__).parent.resolve()
DEFAULT_SUBMISSIONS_FOLDER = SCRIPT_DIR / "submissions"
GROUND_TRUTH_FOLDER = SCRIPT_DIR / "ground_truth"

TRAIN_CSV = "train.csv"
TEST_CSV = "test.csv"
TEST_INTERNAL_CSV = "test_internal.csv"
TARGET_COLUMN = "z"
REPORTS_SUBDIR = "reports"


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class DatasetInfo:
    name: str
    folder_path: Path
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    ground_truth: np.ndarray


@dataclass
class EvaluationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    mse: float
    rmse: float
    is_classification: bool
    confusion_mat: Optional[np.ndarray] = None
    class_labels: Optional[List] = None


@dataclass
class EvaluationResult:
    submission_name: str
    dataset_name: str
    success: bool
    metrics: Optional[EvaluationMetrics] = None
    predictions: Optional[np.ndarray] = None
    ground_truth: Optional[np.ndarray] = None
    test_df: Optional[pd.DataFrame] = None
    error_message: Optional[str] = None
    execution_time: Optional[float] = None


# =============================================================================
# Sandboxed Execution with PyTorch Support
# =============================================================================

def run_prediction_sandboxed(
    submission_code: str,
    train_data: dict,
    test_data: dict,
    result_queue: multiprocessing.Queue
):
    """Run prediction in subprocess with PyTorch CPU support."""
    try:
        import warnings
        warnings.filterwarnings('ignore')
        
        # Force CPU mode BEFORE any torch imports
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        
        import numpy as np
        import pandas as pd
        
        # Setup torch with CPU fallback
        try:
            import torch
            
            # Patch torch.cuda.is_available to always return False
            torch.cuda.is_available = lambda: False
            
            # Patch .cuda() method on tensors
            _original_cuda = torch.Tensor.cuda
            torch.Tensor.cuda = lambda self, *args, **kwargs: self.cpu()
            
            # Patch nn.Module.cuda()
            _original_module_cuda = torch.nn.Module.cuda
            torch.nn.Module.cuda = lambda self, *args, **kwargs: self.cpu()
            
            # Patch torch.device
            _original_device = torch.device
            def _safe_device(arg):
                if isinstance(arg, str) and 'cuda' in arg.lower():
                    return _original_device('cpu')
                return _original_device(arg)
            torch.device = _safe_device
            
        except ImportError:
            pass
        
        # Reconstruct DataFrames
        train_df = pd.DataFrame(train_data)
        test_df = pd.DataFrame(test_data)
        
        # Execute submission
        exec_globals = {'__builtins__': __builtins__, '__name__': '__main__'}
        exec(submission_code, exec_globals)
        
        if 'predict' not in exec_globals:
            result_queue.put({'success': False, 'error': "Function 'predict' not found"})
            return
        
        predictions = exec_globals['predict'](train_df.copy(), test_df.copy())
        
        # Convert to list for serialization
        if hasattr(predictions, 'detach'):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(predictions, pd.Series):
            predictions = predictions.values
        if isinstance(predictions, np.ndarray):
            predictions = predictions.flatten().tolist()
        elif not isinstance(predictions, list):
            predictions = list(predictions)
        
        result_queue.put({'success': True, 'predictions': predictions})
        
    except Exception as e:
        tb = traceback.format_exc()
        result_queue.put({
            'success': False,
            'error': f"{type(e).__name__}: {str(e)}",
            'traceback': tb
        })


def execute_prediction(
    submission_path: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    timeout: int = MAX_EXECUTION_TIME
) -> Tuple[bool, Any, Optional[str]]:
    """Execute submission in subprocess with timeout."""
    
    try:
        with open(submission_path, 'r', encoding='utf-8', errors='ignore') as f:
            code = f.read()
    except Exception as e:
        return False, None, f"Cannot read file: {e}"
    
    train_data = train_df.to_dict('list')
    test_data = test_df.to_dict('list')
    
    result_queue = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=run_prediction_sandboxed,
        args=(code, train_data, test_data, result_queue)
    )
    
    process.start()
    process.join(timeout=timeout)
    
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
        return False, None, f"Timeout after {timeout}s"
    
    try:
        result = result_queue.get_nowait()
    except:
        return False, None, "No result from subprocess"
    
    if result['success']:
        return True, np.array(result['predictions']), None
    else:
        return False, None, result.get('error', 'Unknown error')


# =============================================================================
# Data Loading
# =============================================================================

def load_csv_file(filepath: Path) -> pd.DataFrame:
    if not filepath.exists():
        raise FileNotFoundError(f"Not found: {filepath}")
    return pd.read_csv(filepath)


def discover_datasets(submissions_folder: Path, ground_truth_folder: Path) -> List[DatasetInfo]:
    datasets = []
    dataset_names = set()
    
    for subfolder in submissions_folder.iterdir():
        if subfolder.is_dir() and not subfolder.name.startswith('.') and subfolder.name != REPORTS_SUBDIR:
            dataset_names.add(subfolder.name)
    
    if not dataset_names:
        if (submissions_folder / TRAIN_CSV).exists():
            dataset_names.add("default")
    
    for name in sorted(dataset_names):
        sub_path = submissions_folder / name if name != "default" else submissions_folder
        gt_path = ground_truth_folder / name if name != "default" else ground_truth_folder
        
        gt_file = gt_path / TEST_INTERNAL_CSV
        if not gt_file.exists():
            print(f"  ⚠️  Skipping '{name}': No ground truth")
            continue
        
        print(f"\n  📁 Loading: {name}")
        
        try:
            train_df = load_csv_file(sub_path / TRAIN_CSV)
            test_df = load_csv_file(sub_path / TEST_CSV)
            test_internal_df = pd.read_csv(gt_file)
            
            if TARGET_COLUMN not in test_internal_df.columns:
                print(f"    ⚠️  No '{TARGET_COLUMN}' column")
                continue
            
            ground_truth = test_internal_df[TARGET_COLUMN].values
            
            if TARGET_COLUMN in test_df.columns:
                test_df = test_df.drop(columns=[TARGET_COLUMN])
            
            datasets.append(DatasetInfo(name, sub_path, train_df, test_df, ground_truth))
            print(f"    ✓ {len(train_df)} train, {len(ground_truth)} test samples")
            
        except Exception as e:
            print(f"    ⚠️  Error: {e}")
    
    return datasets


def discover_submissions(folder_path: Path) -> List[Tuple[Path, str]]:
    excluded = {
        "evaluator.py", "sample_submission.py", "__init__.py",
        "functions.py", "generator1.py", "generator2.py", "generator3.py",
        "image_conv.py", "test_file.py",
    }
    
    submissions = []
    for f in folder_path.glob("*.py"):
        if f.name.startswith("_") or f.name.lower() in excluded:
            continue
        submissions.append((f, f.stem))
    
    return sorted(submissions, key=lambda x: x[1].lower())


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(predictions: np.ndarray, ground_truth: np.ndarray) -> EvaluationMetrics:
    unique_vals = np.unique(ground_truth)
    is_clf = len(unique_vals) <= 20 and np.all(np.isclose(ground_truth, np.round(ground_truth)))
    
    mse = mean_squared_error(ground_truth, predictions)
    rmse = np.sqrt(mse)
    
    pred_cls = np.round(predictions).astype(int)
    true_cls = np.round(ground_truth).astype(int)
    labels = np.unique(np.concatenate([true_cls, pred_cls]))
    avg = 'binary' if len(labels) == 2 else 'weighted'
    
    return EvaluationMetrics(
        accuracy=accuracy_score(true_cls, pred_cls),
        precision=precision_score(true_cls, pred_cls, average=avg, zero_division=0),
        recall=recall_score(true_cls, pred_cls, average=avg, zero_division=0),
        f1=f1_score(true_cls, pred_cls, average=avg, zero_division=0),
        mse=mse,
        rmse=rmse,
        is_classification=is_clf,
        confusion_mat=confusion_matrix(true_cls, pred_cls, labels=labels),
        class_labels=labels.tolist()
    )


def validate_predictions(predictions: Any, expected_len: int) -> np.ndarray:
    if predictions is None:
        raise ValueError("predict() returned None")
    
    if hasattr(predictions, 'detach'):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(predictions, pd.Series):
        predictions = predictions.values
    if isinstance(predictions, list):
        predictions = np.array(predictions)
    
    predictions = predictions.flatten()
    
    if len(predictions) != expected_len:
        raise ValueError(f"Got {len(predictions)} predictions, expected {expected_len}")
    if np.sum(pd.isna(predictions)) > 0:
        raise ValueError("Predictions contain NaN values")
    
    return predictions


# =============================================================================
# Visualization
# =============================================================================

def sanitize_name(name: str) -> str:
    return re.sub(r'[^\w\-]', '_', name)


def create_confusion_matrix_plot(conf_mat: np.ndarray, labels: List, path: Path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def create_error_plot(pred: np.ndarray, truth: np.ndarray, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].scatter(truth, pred, alpha=0.5)
    mn, mx = min(truth.min(), pred.min()), max(truth.max(), pred.max())
    axes[0].plot([mn, mx], [mn, mx], 'r--')
    axes[0].set_xlabel('Actual')
    axes[0].set_ylabel('Predicted')
    axes[0].set_title('Predicted vs Actual')
    
    residuals = pred - truth
    axes[1].scatter(truth, residuals, alpha=0.5)
    axes[1].axhline(0, color='r', linestyle='--')
    axes[1].set_xlabel('Actual')
    axes[1].set_ylabel('Residual')
    axes[1].set_title('Residuals')
    
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def create_3d_plots(test_df, pred, truth, path_orig, path_pred, path_comp):
    from mpl_toolkits.mplot3d import Axes3D
    
    x = test_df['x'].values if 'x' in test_df.columns else test_df.iloc[:, 0].values
    y = test_df['y'].values if 'y' in test_df.columns else test_df.iloc[:, 1].values
    vmin, vmax = min(truth.min(), pred.min()), max(truth.max(), pred.max())
    
    # Ground truth
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, truth, c=truth, cmap='viridis', s=50, vmin=vmin, vmax=vmax)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.set_title('Ground Truth')
    ax.view_init(25, 45)
    plt.savefig(path_orig, dpi=150)
    plt.close()
    
    # Predictions
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, pred, c=pred, cmap='viridis', s=50, vmin=vmin, vmax=vmax)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.set_title('Predictions')
    ax.view_init(25, 45)
    plt.savefig(path_pred, dpi=150)
    plt.close()
    
    # Comparison
    fig = plt.figure(figsize=(16, 7))
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(x, y, truth, c=truth, cmap='viridis', s=40, vmin=vmin, vmax=vmax)
    ax1.set_title('Ground Truth')
    ax1.view_init(25, 45)
    
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(x, y, pred, c=pred, cmap='viridis', s=40, vmin=vmin, vmax=vmax)
    ax2.set_title('Predictions')
    ax2.view_init(25, 45)
    
    plt.suptitle('Comparison')
    plt.tight_layout()
    plt.savefig(path_comp, dpi=150)
    plt.close()


# =============================================================================
# PDF Report
# =============================================================================

def generate_pdf_report(result: EvaluationResult, output_path: Path, temp_dir: Path):
    doc = SimpleDocTemplate(str(output_path), pagesize=letter,
                            rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72)
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle('Title', parent=styles['Title'], fontSize=24, spaceAfter=30)
    heading_style = ParagraphStyle('Heading', parent=styles['Heading1'], fontSize=16, spaceAfter=12, spaceBefore=20)
    
    story = []
    story.append(Paragraph("ML Competition Report", title_style))
    story.append(Spacer(1, 20))
    
    info = [
        ["Submission:", result.submission_name],
        ["Dataset:", result.dataset_name],
        ["Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["Status:", "✓ Success" if result.success else "✗ Failed"],
    ]
    if result.execution_time:
        info.append(["Time:", f"{result.execution_time:.2f}s"])
    
    tbl = Table(info, colWidths=[2*inch, 4*inch])
    tbl.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 30))
    
    if not result.success:
        story.append(Paragraph("Error", heading_style))
        err = (result.error_message or "Unknown")[:500].replace('<', '&lt;').replace('>', '&gt;')
        story.append(Paragraph(f"<font color='red'>{err}</font>", styles['Normal']))
    else:
        m = result.metrics
        story.append(Paragraph("Metrics", heading_style))
        
        metrics_data = [
            ["Metric", "Value"],
            ["Accuracy", f"{m.accuracy:.4f}"],
            ["Precision", f"{m.precision:.4f}"],
            ["Recall", f"{m.recall:.4f}"],
            ["F1 Score", f"{m.f1:.4f}"],
            ["MSE", f"{m.mse:.6f}"],
            ["RMSE", f"{m.rmse:.6f}"],
        ]
        
        tbl = Table(metrics_data, colWidths=[3*inch, 2*inch])
        tbl.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 20))
        
        safe = sanitize_name(f"{result.submission_name}_{result.dataset_name}")
        
        # Confusion matrix
        if m.confusion_mat is not None:
            story.append(Paragraph("Confusion Matrix", heading_style))
            cm_path = temp_dir / f"cm_{safe}.png"
            create_confusion_matrix_plot(m.confusion_mat, m.class_labels, cm_path)
            if cm_path.exists():
                story.append(Image(str(cm_path), width=5*inch, height=4*inch))
            story.append(Spacer(1, 20))
        
        # Error plot
        story.append(Paragraph("Prediction Analysis", heading_style))
        err_path = temp_dir / f"err_{safe}.png"
        create_error_plot(result.predictions, result.ground_truth, err_path)
        if err_path.exists():
            story.append(Image(str(err_path), width=6*inch, height=2.5*inch))
        
        # 3D plots
        if result.test_df is not None and 'x' in result.test_df.columns:
            story.append(PageBreak())
            story.append(Paragraph("3D Visualization", heading_style))
            
            p1 = temp_dir / f"3d_orig_{safe}.png"
            p2 = temp_dir / f"3d_pred_{safe}.png"
            p3 = temp_dir / f"3d_comp_{safe}.png"
            create_3d_plots(result.test_df, result.predictions, result.ground_truth, p1, p2, p3)
            
            if p1.exists():
                story.append(Image(str(p1), width=5*inch, height=4*inch))
            if p2.exists():
                story.append(Image(str(p2), width=5*inch, height=4*inch))
            story.append(PageBreak())
            if p3.exists():
                story.append(Image(str(p3), width=6.5*inch, height=3*inch))
    
    doc.build(story)


# =============================================================================
# Main Pipeline
# =============================================================================

def evaluate_submission(
    submission_path: Path,
    display_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ground_truth: np.ndarray,
    dataset_name: str
) -> EvaluationResult:
    
    print(f"\n  📝 {display_name}")
    
    import time
    start = time.time()
    
    success, predictions, error = execute_prediction(submission_path, train_df, test_df)
    exec_time = time.time() - start
    
    if not success:
        print(f"    ❌ {error[:80]}")
        return EvaluationResult(display_name, dataset_name, False, error_message=error, execution_time=exec_time)
    
    try:
        predictions = validate_predictions(predictions, len(ground_truth))
    except ValueError as e:
        print(f"    ❌ {e}")
        return EvaluationResult(display_name, dataset_name, False, error_message=str(e), execution_time=exec_time)
    
    metrics = compute_metrics(predictions, ground_truth)
    print(f"    ✓ Acc={metrics.accuracy:.4f} F1={metrics.f1:.4f} MSE={metrics.mse:.6f} ({exec_time:.1f}s)")
    
    return EvaluationResult(
        display_name, dataset_name, True, metrics,
        predictions, ground_truth, test_df, execution_time=exec_time
    )


def run_pipeline(folder_path: Path, gt_path: Path):
    folder = folder_path.resolve()
    gt_folder = gt_path.resolve()
    
    print("=" * 70)
    print("🎯 Evaluatinator - ML Competition Evaluator")
    print("=" * 70)
    print(f"\n📁 Submissions: {folder}")
    print(f"📁 Ground truth: {gt_folder}")
    
    if not folder.exists() or not gt_folder.exists():
        print("❌ Folder not found!")
        sys.exit(1)
    
    print("\n📂 Loading datasets...")
    datasets = discover_datasets(folder, gt_folder)
    if not datasets:
        print("❌ No datasets found!")
        sys.exit(1)
    
    print(f"\n✓ {len(datasets)} dataset(s): {', '.join(d.name for d in datasets)}")
    
    submissions = discover_submissions(folder)
    if not submissions:
        print("⚠️  No submissions found")
        sys.exit(0)
    
    print(f"\n📋 {len(submissions)} submission(s)")
    
    reports_dir = folder / REPORTS_SUBDIR
    reports_dir.mkdir(exist_ok=True)
    temp_dir = reports_dir / "temp"
    temp_dir.mkdir(exist_ok=True)
    
    print("\n" + "=" * 70)
    print("EVALUATION")
    print("=" * 70)
    
    results = []
    
    for dataset in datasets:
        print(f"\n{'─' * 50}")
        print(f"📊 {dataset.name}")
        print(f"{'─' * 50}")
        
        for path, name in submissions:
            result = evaluate_submission(path, name, dataset.train_df, dataset.test_df, dataset.ground_truth, dataset.name)
            results.append(result)
            
            safe = sanitize_name(f"{name}_{dataset.name}")
            generate_pdf_report(result, reports_dir / f"report_{safe}.pdf", temp_dir)
    
    # Cleanup
    for f in temp_dir.glob("*.png"):
        f.unlink()
    try:
        temp_dir.rmdir()
    except:
        pass
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    
    successful = [r for r in results if r.success]
    failed = [r for r in results if not r.success]
    
    print(f"\n✓ Success: {len(successful)}/{len(results)}")
    print(f"✗ Failed: {len(failed)}/{len(results)}")
    
    for dataset in datasets:
        ds_results = sorted([r for r in successful if r.dataset_name == dataset.name], key=lambda r: r.metrics.mse)
        if not ds_results:
            continue
        
        print(f"\n📊 {dataset.name} (sorted by MSE):")
        print(f"{'Rank':<5} {'Submission':<35} {'Acc':>7} {'F1':>7} {'MSE':>12} {'RMSE':>12}")
        print("-" * 80)
        
        for i, r in enumerate(ds_results, 1):
            m = r.metrics
            nm = r.submission_name[:33] + '..' if len(r.submission_name) > 35 else r.submission_name
            print(f"{i:<5} {nm:<35} {m.accuracy:>7.4f} {m.f1:>7.4f} {m.mse:>12.6f} {m.rmse:>12.6f}")
    
    if failed:
        print("\n❌ Failed:")
        for r in failed:
            print(f"  • {r.submission_name} ({r.dataset_name})")
    
    # CSV summary
    summary = []
    for r in results:
        row = {
            'submission': r.submission_name,
            'dataset': r.dataset_name,
            'success': r.success,
            'accuracy': r.metrics.accuracy if r.success else None,
            'precision': r.metrics.precision if r.success else None,
            'recall': r.metrics.recall if r.success else None,
            'f1': r.metrics.f1 if r.success else None,
            'mse': r.metrics.mse if r.success else None,
            'rmse': r.metrics.rmse if r.success else None,
            'time': r.execution_time,
            'error': r.error_message if not r.success else None
        }
        summary.append(row)
    
    csv_path = reports_dir / "summary.csv"
    pd.DataFrame(summary).to_csv(csv_path, index=False)
    
    print(f"\n📁 Reports: {reports_dir}")
    print(f"📊 Summary: {csv_path}")
    print("\n✅ Done!")


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    
    parser = argparse.ArgumentParser(description="ML Competition Evaluator")
    parser.add_argument('-f', '--folder', type=Path, default=DEFAULT_SUBMISSIONS_FOLDER)
    parser.add_argument('-g', '--ground-truth', type=Path, default=GROUND_TRUTH_FOLDER)
    args = parser.parse_args()
    
    run_pipeline(args.folder, args.ground_truth)

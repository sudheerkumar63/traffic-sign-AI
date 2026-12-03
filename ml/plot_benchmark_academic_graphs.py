"""
Academic Benchmark Visualizations: TrafficSignCNN vs Ultralytics YOLO11n-cls.
Generates 5 publication-ready, high-resolution figures for academic project review:
1. Overall Performance Comparison (Accuracy, F1, Latency, Size)
2. Per-Class Accuracy Analysis across all 43 GTSRB classes
3. Side-by-Side Normalized Confusion Matrices
4. Environmental Robustness & Degradation Curves
5. Accuracy-Latency-Size Pareto Frontier
Saves figures to docs/benchmark_figures/
"""

import os
import sys
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

venv_yolo_pkgs = os.path.join(BASE_DIR, ".venv-yolo", "Lib", "site-packages")
if os.path.exists(venv_yolo_pkgs) and venv_yolo_pkgs not in sys.path:
    sys.path.insert(1, venv_yolo_pkgs)

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BENCHMARK_JSON = os.path.join(BASE_DIR, "model_weights", "cnn_vs_yolo_benchmark.json")
ENV_JSON = os.path.join(BASE_DIR, "model_weights", "environmental_robustness_benchmark.json")
OUT_DIR = os.path.join(BASE_DIR, "docs", "benchmark_figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Styling palette
COLOR_CNN = "#1f77b4"      # Deep Royal Blue
COLOR_YOLO = "#ff7f0e"     # Vivid Safety Orange
COLOR_ACCENT = "#2ca02c"   # Forest Green
BG_COLOR = "#fbfbfb"

plt.rcParams.update({
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Helvetica", "Arial"],
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.titlesize": 14,
    "figure.facecolor": "white",
    "axes.facecolor": BG_COLOR,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--"
})

def plot_fig1_overall(benchmark):
    cnn = benchmark["models_summary"]["TrafficSignCNN"]
    yolo = benchmark["models_summary"]["YOLO11n_cls"]

    metrics = ["Top-1 Acc", "Top-5 Acc", "Macro F1", "Weighted F1"]
    cnn_vals = [cnn["top1_accuracy"] * 100, cnn["top5_accuracy"] * 100, cnn["macro_f1"] * 100, cnn["weighted_f1"] * 100]
    yolo_vals = [yolo["top1_accuracy"] * 100, yolo["top5_accuracy"] * 100, yolo["macro_f1"] * 100, yolo["weighted_f1"] * 100]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={'width_ratios': [2.2, 1, 1]})

    # 1. Accuracy & F1
    x = np.arange(len(metrics))
    width = 0.35
    rects1 = ax1.bar(x - width/2, cnn_vals, width, label='TrafficSignCNN (48x48)', color=COLOR_CNN, edgecolor='black', linewidth=0.8)
    rects2 = ax1.bar(x + width/2, yolo_vals, width, label='YOLO11n-cls (64x64)', color=COLOR_YOLO, edgecolor='black', linewidth=0.8)

    ax1.set_ylabel('Percentage (%)')
    ax1.set_title('Classification Accuracy & F1 Metrics on 12,630 Test Signs', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.set_ylim(70, 103)
    ax1.legend(loc='lower right', framealpha=0.9)

    for rect in rects1:
        h = rect.get_height()
        ax1.annotate(f'{h:.2f}%', xy=(rect.get_x() + rect.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
    for rect in rects2:
        h = rect.get_height()
        ax1.annotate(f'{h:.2f}%', xy=(rect.get_x() + rect.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 2. Latency
    models = ['TrafficSignCNN', 'YOLO11n-cls']
    latencies = [cnn['avg_latency_ms'], yolo['avg_latency_ms']]
    b_lat = ax2.bar(models, latencies, color=[COLOR_CNN, COLOR_YOLO], width=0.55, edgecolor='black', linewidth=0.8)
    ax2.set_ylabel('Latency (ms / image on CPU)')
    ax2.set_title('Inference Latency (Scoped)', fontweight='bold')
    # Explicit timing scope annotations
    ax2.annotate('2.60 ms (Fwd)\n2.73 ms (E2E)', xy=(b_lat[0].get_x() + b_lat[0].get_width()/2, latencies[0]),
                 xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax2.annotate('3.94 ms\n(E2E Predict)', xy=(b_lat[1].get_x() + b_lat[1].get_width()/2, latencies[1]),
                 xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax2.set_ylim(0, max(latencies) * 1.35)

    # 3. Model Size
    sizes = [cnn['model_size_mb'], yolo['model_size_mb']]
    b_sz = ax3.bar(models, sizes, color=[COLOR_CNN, COLOR_YOLO], width=0.55, edgecolor='black', linewidth=0.8)
    ax3.set_ylabel('Disk Footprint (MB)')
    ax3.set_title('Model Weight Size', fontweight='bold')
    for rect in b_sz:
        h = rect.get_height()
        ax3.annotate(f'{h:.2f} MB', xy=(rect.get_x() + rect.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax3.set_ylim(0, max(sizes) * 1.25)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig1_overall_performance_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[FIG 1] Saved: {out_path}")

def plot_fig2_per_class(benchmark):
    per_class = benchmark["per_class_metrics"]
    cids = sorted([int(k) for k in per_class.keys()])
    
    cnn_accs = [per_class[str(c)]["cnn_accuracy"] * 100 for c in cids]
    yolo_accs = [per_class[str(c)]["yolo_accuracy"] * 100 for c in cids]
    labels = [f"#{c:02d} {per_class[str(c)]['name'][:22]}" for c in cids]

    fig, ax = plt.subplots(figsize=(14, 18))
    y = np.arange(len(cids))
    height = 0.38

    ax.barh(y + height/2, cnn_accs, height, label='TrafficSignCNN', color=COLOR_CNN, alpha=0.9, edgecolor='black', linewidth=0.5)
    ax.barh(y - height/2, yolo_accs, height, label='YOLO11n-cls', color=COLOR_YOLO, alpha=0.9, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Per-Class Test Accuracy (%)', fontweight='bold')
    ax.set_title('Per-Class Accuracy Benchmark Across All 43 GTSRB Classes (12,630 Test Samples)', fontweight='bold', pad=15)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()  # Top-down order (0 to 42)
    ax.set_xlim(0, 105)
    ax.axvline(20, color='gray', linestyle=':', alpha=0.35)
    ax.axvline(40, color='gray', linestyle=':', alpha=0.35)
    ax.axvline(60, color='gray', linestyle=':', alpha=0.35)
    ax.axvline(80, color='gray', linestyle=':', alpha=0.35)
    ax.axvline(90, color='gray', linestyle=':', alpha=0.6)
    ax.axvline(95, color='gray', linestyle='--', alpha=0.6)
    ax.axvline(100, color='green', linestyle='-', alpha=0.4)
    ax.legend(loc='lower left', fontsize=11, framealpha=0.95)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig2_per_class_accuracy_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[FIG 2] Saved: {out_path}")

def plot_fig3_confusion_matrices(benchmark):
    cm_cnn = np.array(benchmark["confusion_matrices"]["TrafficSignCNN"], dtype=float)
    cm_yolo = np.array(benchmark["confusion_matrices"]["YOLO11n_cls"], dtype=float)

    # Normalize rows (recall / true class)
    row_sums_cnn = cm_cnn.sum(axis=1, keepdims=True)
    row_sums_cnn[row_sums_cnn == 0] = 1.0
    norm_cnn = cm_cnn / row_sums_cnn

    row_sums_yolo = cm_yolo.sum(axis=1, keepdims=True)
    row_sums_yolo[row_sums_yolo == 0] = 1.0
    norm_yolo = cm_yolo / row_sums_yolo

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.5))

    im1 = ax1.imshow(norm_cnn, cmap='Blues', vmin=0, vmax=1.0, aspect='equal')
    ax1.set_title(f"TrafficSignCNN Normalized Confusion Matrix\n(Top-1 Acc: {benchmark['models_summary']['TrafficSignCNN']['top1_accuracy']*100:.2f}%)", fontweight='bold')
    ax1.set_xlabel('Predicted Class (0 - 42)')
    ax1.set_ylabel('True Class (0 - 42)')

    im2 = ax2.imshow(norm_yolo, cmap='Oranges', vmin=0, vmax=1.0, aspect='equal')
    ax2.set_title(f"YOLO11n-cls Normalized Confusion Matrix\n(Top-1 Acc: {benchmark['models_summary']['YOLO11n_cls']['top1_accuracy']*100:.2f}%)", fontweight='bold')
    ax2.set_xlabel('Predicted Class (0 - 42)')
    ax2.set_ylabel('True Class (0 - 42)')

    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label('Recall Rate')
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label('Recall Rate')

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig3_side_by_side_confusion_matrices.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[FIG 3] Saved: {out_path}")

def plot_fig4_environmental(env_data):
    real_data = env_data["realistic_photographic_degradations"]
    conditions = ["clean", "defocus_blur", "motion_blur", "fog", "low_light", "sensor_noise"]
    display_names = ["Clean Baseline", "Defocus Blur", "Motion Blur", "Atmospheric Fog", "Low Light", "Sensor Noise"]

    cnn_accs = [real_data[c]["cnn_accuracy"] * 100 for c in conditions]
    yolo_accs = [real_data[c]["yolo_accuracy"] * 100 for c in conditions]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Bar comparison under realistic corruptions
    x = np.arange(len(conditions))
    width = 0.35
    ax1.bar(x - width/2, cnn_accs, width, label='TrafficSignCNN', color=COLOR_CNN, edgecolor='black', linewidth=0.8)
    ax1.bar(x + width/2, yolo_accs, width, label='YOLO11n-cls', color=COLOR_YOLO, edgecolor='black', linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(display_names, rotation=25, ha='right')
    ax1.set_ylabel('Top-1 Accuracy (%)')
    ax1.set_title('Degradation Robustness on Photographic Signs', fontweight='bold')
    ax1.set_ylim(0, 105)
    ax1.legend(loc='lower left')

    # Synthetic Environmental suites (val_clear..val_lowlight)
    synth_data = env_data["synthetic_environmental_suites"]
    suites = ["val_clear", "val_rain", "val_fog", "val_glare", "val_blur", "val_lowlight"]
    suite_labels = ["Clear (Synth)", "Rain (Synth)", "Fog (Synth)", "Glare (Synth)", "Blur (Synth)", "LowLight (Synth)"]
    cnn_synth = [synth_data[s]["cnn_accuracy"] * 100 for s in suites]
    yolo_synth = [synth_data[s]["yolo_accuracy"] * 100 for s in suites]

    xs = np.arange(len(suites))
    ax2.plot(xs, cnn_synth, marker='o', linewidth=2.5, markersize=8, label='TrafficSignCNN', color=COLOR_CNN)
    ax2.plot(xs, yolo_synth, marker='s', linewidth=2.5, markersize=8, label='YOLO11n-cls', color=COLOR_YOLO)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(suite_labels, rotation=25, ha='right')
    ax2.set_ylabel('Accuracy on Synthetic Suites (%)')
    ax2.set_title('Legacy Synthetic Suite Evaluation (43 Toy Signs)', fontweight='bold')
    ax2.set_ylim(0, 105)
    ax2.legend(loc='upper right')

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig4_environmental_robustness_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[FIG 4] Saved: {out_path}")

def plot_fig5_pareto(benchmark):
    cnn = benchmark["models_summary"]["TrafficSignCNN"]
    yolo = benchmark["models_summary"]["YOLO11n_cls"]

    fig, ax = plt.subplots(figsize=(8, 6))

    # Scatter: X = Latency (ms), Y = Top-1 Accuracy (%), Size = Model Size
    ax.scatter([cnn["avg_latency_ms"]], [cnn["top1_accuracy"] * 100], 
               s=cnn["model_size_mb"] * 120, color=COLOR_CNN, alpha=0.75, edgecolors='black', linewidth=1.5, label='TrafficSignCNN')
    ax.scatter([yolo["avg_latency_ms"]], [yolo["top1_accuracy"] * 100], 
               s=yolo["model_size_mb"] * 120, color=COLOR_YOLO, alpha=0.75, edgecolors='black', linewidth=1.5, label='YOLO11n-cls')

    ax.annotate(f"TrafficSignCNN\nAcc: {cnn['top1_accuracy']*100:.2f}%\nFwd: {cnn['avg_latency_ms']:.2f}ms (E2E: 2.73ms)\nSize: {cnn['model_size_mb']:.1f}MB",
                xy=(cnn["avg_latency_ms"], cnn["top1_accuracy"] * 100),
                xytext=(15, -15), textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.5", fc="#e8f0fe", ec=COLOR_CNN, lw=1.5),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2", color=COLOR_CNN))

    ax.annotate(f"YOLO11n-cls\nAcc: {yolo['top1_accuracy']*100:.2f}%\nE2E: {yolo['avg_latency_ms']:.2f}ms\nSize: {yolo['model_size_mb']:.1f}MB",
                xy=(yolo["avg_latency_ms"], yolo["top1_accuracy"] * 100),
                xytext=(15, 10), textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.5", fc="#fff2e6", ec=COLOR_YOLO, lw=1.5),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.2", color=COLOR_YOLO))

    ax.set_xlabel('CPU Single-Image Inference Latency (ms) [Lower is Better]', fontweight='bold')
    ax.set_ylabel('Official Test Top-1 Accuracy (%) [Higher is Better]', fontweight='bold')
    ax.set_title('Accuracy vs. Latency vs. Size (Bubble Area ~ Disk Footprint)', fontweight='bold', pad=15)
    
    # Range
    min_lat = min(cnn["avg_latency_ms"], yolo["avg_latency_ms"]) * 0.7
    max_lat = max(cnn["avg_latency_ms"], yolo["avg_latency_ms"]) * 1.35
    ax.set_xlim(min_lat, max_lat)
    ax.set_ylim(75, 102)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig5_efficiency_pareto_frontier.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[FIG 5] Saved: {out_path}")

def generate_all_plots():
    if not os.path.exists(BENCHMARK_JSON):
        print(f"Benchmark JSON not found: {BENCHMARK_JSON}. Run ml/benchmark_cnn_vs_yolo.py first.")
        return

    with open(BENCHMARK_JSON, "r") as f:
        benchmark = json.load(f)

    plot_fig1_overall(benchmark)
    plot_fig2_per_class(benchmark)
    plot_fig3_confusion_matrices(benchmark)
    plot_fig5_pareto(benchmark)

    if os.path.exists(ENV_JSON):
        with open(ENV_JSON, "r") as f:
            env_data = json.load(f)
        plot_fig4_environmental(env_data)

    print(f"\n[ALL PLOTS GENERATED] Publication figures saved to {OUT_DIR}")

if __name__ == "__main__":
    generate_all_plots()

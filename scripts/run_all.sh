#!/bin/bash
# ============================================================================
# V4-9 Full Experiment Pipeline
# ============================================================================
#
# V4-9: Combined (Stage 1 (Rule-based) + Stage 2 (Incremental)) Clause Credit Assignment
#
# Phase 1: Main Experiment (Qwen2.5-Coder-7B-Instruct, 10 epochs)
# Phase 2: Model Size Scaling (14B)
# Phase 3: OmniSQL Models (7B, 14B)
# Phase 4: Cross-Model (DeepSeek-Coder-6.7B)
#
# Usage:
#   bash run_all_v49.sh           # Run all phases
#   bash run_all_v49.sh 1         # Run only Phase 1
#   bash run_all_v49.sh 1 2       # Run Phase 1 and 2
#   bash run_all_v49.sh 2 3 4     # Run Phase 2, 3, 4
# ============================================================================

cd "$(dirname "$0")/.." # Project root

# Parse arguments - if no args, run all phases
if [ $# -eq 0 ]; then
    PHASES="1 2 3 4"
else
    PHASES="$@"
fi

echo "=============================================="
echo "V4-9 Experiment Pipeline"
echo "Combined (Rule-based + Incremental)"
echo "Phases to run: $PHASES"
echo "=============================================="

# run_phase_1() {
#     echo ""
#     echo "=============================================="
#     echo "Phase 1: Main Experiment (V4-9)"
#     echo "  - Qwen2.5-Coder-7B-Instruct"
#     echo "  - 10 epochs"
#     echo "  - Combined: Rule-based + Incremental"
#     echo "=============================================="
#     bash sh/train_7b_v49.sh
#     echo "Phase 1 complete!"
# }

run_phase_1() {
    echo "=============================================="
    echo " V4-9 Ablation Study"
    echo "=============================================="
    echo ""
    echo "Experiments:"
    echo "  1. V4-9 Mis_C_Ex_U: Mismatch=Clause, Exec=Uniform"
    echo "  2. V4-9 Mis_U_Ex_C: Mismatch=Uniform, Exec=Clause"
    echo "  3. V4-9 Mis_U_Ex_U: Both Uniform (Baseline)"
    echo ""
    echo "Each: 7 epochs, Qwen2.5-Coder-7B-Instruct"
    echo "=============================================="
    echo ""

    # Run V4-9 Mis_C_Ex_U
    echo "[1/3] Starting V4-9 Mis_C_Ex_U..."
    echo "=============================================="
    bash sh/train_7b_v49_Mis_C_Ex_U.sh
    echo ""
    echo "[1/3] V4-9 Mis_C_Ex_U Complete!"
    echo ""

    # Run V4-9 Mis_U_Ex_C
    echo "[2/3] Starting V4-9 Mis_U_Ex_C..."
    echo "=============================================="
    bash sh/train_7b_v49_Mis_U_Ex_C.sh
    echo ""
    echo "[2/3] V4-9 Mis_U_Ex_C Complete!"
    echo ""

    # Run V4-9 Mis_U_Ex_U (Baseline)
    echo "[3/3] Starting V4-9 Mis_U_Ex_U (Baseline)..."
    echo "=============================================="
    bash sh/train_7b_v49_Mis_U_Ex_U.sh
    echo ""
    echo "[3/3] V4-9 Mis_U_Ex_U Complete!"
    echo ""
}

run_phase_2() {
    echo ""
    echo "=============================================="
    echo "Phase 2: Model Size Scaling"
    echo "  - Qwen2.5-Coder-14B-Instruct"
    echo "=============================================="

    echo ""
    echo "[2-1/1] Training 14B model..."
    bash sh/train_14b_v49.sh

    echo "Phase 2 complete!"
}

run_phase_3() {
    echo ""
    echo "=============================================="
    echo "Phase 3: OmniSQL Models"
    echo "  - OmniSQL-7B"
    echo "  - OmniSQL-14B"
    echo "=============================================="

    echo ""
    echo "[3-1/2] Training OmniSQL-7B..."
    bash sh/train_omnisql7b_v49.sh

    echo ""
    echo "[3-2/2] Training OmniSQL-14B..."
    bash sh/train_omnisql14b_v49.sh

    echo "Phase 3 complete!"
}

run_phase_4() {
    echo ""
    echo "=============================================="
    echo "Phase 4: Cross-Model Experiments"
    echo "  - DeepSeek-Coder-6.7B-Instruct"
    echo "  - (verifies generalization beyond Qwen)"
    echo "=============================================="

    echo ""
    echo "[4-1/1] Training DeepSeek-Coder-6.7B..."
    bash sh/train_deepseek7b_v49.sh

    echo "Phase 4 complete!"
}

# Run selected phases
for phase in $PHASES; do
    case $phase in
        1) run_phase_1 ;;
        2) run_phase_2 ;;
        3) run_phase_3 ;;
        4) run_phase_4 ;;
        *) echo "Unknown phase: $phase (valid: 1-4)" ;;
    esac
done

echo ""
echo "=============================================="
echo "All selected phases completed!"
echo "=============================================="
echo ""
echo "Results saved to:"
echo "  - logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-V4-9-combined/"
echo "  - logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-14B-Instruct-V4-9-combined/"
echo "  - logs/CA-SQL-V4/8GPU-OmniSQL-7B-V4-9-combined/"
echo "  - logs/CA-SQL-V4/8GPU-OmniSQL-14B-V4-9-combined/"
echo "  - logs/CA-SQL-V4/8GPU-DeepSeek-Coder-6.7B-Instruct-V4-9-combined/"
echo ""
echo "Check wandb for training curves: CA-SQL-V4"

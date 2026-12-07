"""Frozen v0.6 scan-multidoc protocol constants.

This module is the machine-readable contract for PLUMB-V06-SCAN. Values here
are inputs to the freeze artifact; changing them after the freeze commit is a
protocol deviation, not an implementation detail.
"""

from __future__ import annotations

PROTOCOL_VERSION = "v06-scan-r1"
BENCHMARK_VERSION_V06 = "0.6"
SCAN_TRACK = "PLUMB-V06-SCAN"

PAGE_WIDTH = 768
PAGE_HEIGHT = 1024
PAGES_PER_TASK = 5
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_SIZE = 20
CHAR_PITCH = 13
LINE_PITCH = 27
MAX_ROTATION_DEG = 0.05
LEGIBILITY_MIN_CHAR_AGREEMENT = 0.995

CONTEXT_TOKENS = 8192
RESERVED_OUTPUT_SYSTEM_TOKENS = 512 + 384
MAX_TOKENS = 384
# Qwen2.5-VL uses 28x28 effective merged vision cells for these dimensions.
# 768/28 rounds to 28 cells; 1024/28 rounds to 37 cells.
VISION_CELLS_PER_PAGE = 28 * 37
VISION_TOKEN_BUDGET_FIVE_PAGES = VISION_CELLS_PER_PAGE * PAGES_PER_TASK
PROMPT_TEXT_TOKEN_ESTIMATE = 650
PAPER_TOKEN_BUDGET = {
    "page_width": PAGE_WIDTH,
    "page_height": PAGE_HEIGHT,
    "vision_cells_per_page": VISION_CELLS_PER_PAGE,
    "pages_per_task": PAGES_PER_TASK,
    "estimated_vision_tokens": VISION_TOKEN_BUDGET_FIVE_PAGES,
    "estimated_prompt_text_tokens": PROMPT_TEXT_TOKEN_ESTIMATE,
    "reserved_output_and_system_tokens": RESERVED_OUTPUT_SYSTEM_TOKENS,
    "estimated_total": VISION_TOKEN_BUDGET_FIVE_PAGES + PROMPT_TEXT_TOKEN_ESTIMATE + RESERVED_OUTPUT_SYSTEM_TOKENS,
    "context_tokens": CONTEXT_TOKENS,
    "paper_feasible": VISION_TOKEN_BUDGET_FIVE_PAGES + PROMPT_TEXT_TOKEN_ESTIMATE + RESERVED_OUTPUT_SYSTEM_TOKENS <= CONTEXT_TOKENS,
}

RESOURCE_CAPS = {
    "cpu_hours": 30.0,
    "wall_hours": 72.0,
    "ram_gb": 12.0,
    "cpu_threads": 4,
    "server_processes": 1,
    "generation_extra_threads": 4,
}

# The full operational stop/no-edit rules whose canonical JSON hash must be
# carried by future freeze artifacts. The first registered freeze hashed only
# RESOURCE_CAPS; R28C preserves that artifact and corrects the schema for
# subsequent/supplemental provenance rather than rewriting frozen bytes.
STOP_RULES = {
    "resource_stop": "Stop before benchmark calls as RESOURCE_INFEASIBLE if projected primary inference exceeds 30 CPU-hours, 72 wall-clock hours, 12 GB RAM, or the frozen thread/process caps.",
    "context_stop": "Stop before benchmark calls as RESOURCE_INFEASIBLE if measured prompt+images+reserved output do not fit the frozen context; no silent resizing.",
    "generation_retry": "A page failing oracle or quantitative legibility acceptance is regenerated only within the frozen 40-attempt budget; exhaustion is generation failure, not silent acceptance.",
    "inference_order": "Primary prompts run in frozen seed/task order. No new call starts after 72 wall-hours.",
    "reduced_frame": "If clock exhaustion leaves a common answered prefix of 30-39 per seed, analysis is REDUCED_PREDECLARED and power is recomputed before unblinding; below 30 in any seed, report counts with no reading; never drop a slow seed after the fact.",
    "transport_failure": "Three retries inside one run record; persistent failure is an error row and scores as a parse miss; rows are never deleted.",
    "server_crash": "Restart the identical binary/flags once and resume at the next unanswered prompt; a second crash stops the lane as INCOMPLETE.",
    "stability": "After primary completion, repeat the first 40 answered prompts once with identical inputs/settings; repeats are not pooled into primary scores.",
    "no_post_output_edits": "No prompt, model, quantization, task, seed, parse-rule, threshold, scorer, or frame-enlargement edit after the first benchmark completion is read.",
    "parse_failure": "Parse failure/output concentration routes to model-negative or format failure, never positive interpretation.",
}

MODEL = {
    "id": "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF",
    "revision": "5037fcf163dd95d1e41d1974465f0898ed108ca2",
    "license": "Apache-2.0",
    "files": [
        {"name": "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
         "sha256": "d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12",
         "bytes": 1929901056},
        {"name": "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
         "sha256": "980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904",
         "bytes": 844757728},
    ],
}

RUNTIME = {
    "source": "ggml-org/llama.cpp",
    "tag": "v1.1.1",
    "tag_object": "731c011799cf4944c5655e333ff055c5b6a29902",
    "commit": "1579b02545274244eb159d204218d8dfab37baf0",
    "endpoint": "http://127.0.0.1:18080/v1/chat/completions",
}

DECODING = {
    "temperature": 0.0,
    "top_k": 1,
    "top_p": 1.0,
    "repeat_penalty": 1.0,
    "seed": 0,
    "max_tokens": MAX_TOKENS,
    "context_tokens": CONTEXT_TOKENS,
}

DESIGN_QUADRUPLES = [(9101, 9303, 9404, 9505), (9102, 9304, 9405, 9506)]
# SHA256-whitened audit streams, fixed before measurement. Whitening avoids
# the arithmetic-progression seed family criticized in the design review.
AUDIT_QUADRUPLES = [
    (1268769688, 722826635, 1814857045, 1720146968),
    (1186696959, 884850851, 1517008038, 1183762253),
    (421017026, 1980834885, 358126657, 1119636352),
    (999927520, 619451633, 980230755, 1079231213),
    (1711398987, 826137202, 294197418, 1063863700),
    (145808082, 670636486, 990303109, 995865568),
    (232139348, 603093722, 665833993, 1557820025),
    (1750880678, 1251966867, 142362636, 1876696032),
    (747416323, 1007557899, 1654295403, 849478896),
    (671234637, 307733558, 576159759, 1145448103),
    (512547138, 1261046713, 1422263397, 1848343211),
    (1020441617, 68370948, 682750301, 728507370),
    (613999658, 508900267, 153888003, 1682105975),
    (1739524578, 1991262910, 483552700, 710398064),
    (6853393, 126456573, 1859913883, 964245216),
    (1135072901, 45176435, 19888907, 1982005500),
    (1823123796, 1778350055, 282401515, 527783293),
    (35148258, 1110987028, 1381990246, 1788943657),
    (1815210022, 973514152, 1682787367, 1446879836),
    (1709995329, 1933232992, 1353359487, 1476571510),
]
MODEL_QUADRUPLES = AUDIT_QUADRUPLES[:10]
TRAIN_QUADRUPLE = (4242, 304, 404, 707)
AUDIT_N_PER_SEED = 1000
MODEL_N_PER_SEED = 40
SHUFFLE_SEED = 11
BOOTSTRAP_SEED = 11
BOOTSTRAP_RESAMPLES = 10000
SHUFFLE_PERMUTATIONS = 10000
STABILITY_REPEAT_N = 40

PERCENT_TOLERANCE = 0.0005
MONEY_TOLERANCE = 0.005
LEAK_BOUND = 0.10
LEAK_FAMILYWISE_CONFIDENCE = 0.95

# Nuisance covariates. Direct evidentiary comparisons are excluded by name in
# the freeze; these are nuisance proxies only.
NUISANCE_FIELDS = [
    "application_size_decile", "line_count", "change_order_count", "state",
    "template_id", "waiver_present", "prior_payment_ratio_bucket",
    "cents_digit_pair_bucket", "first_line_position_bucket",
    "difficulty_decile", "current_due_bucket", "waiver_amount_bucket",
]
DIRECT_EVIDENCE_EXEMPTIONS = [
    "line.cumulative vs line.contract_amount",
    "line.percent_complete vs cumulative/contract_amount",
    "change_order.applied_amount vs approved_amount",
    "payapp.current_due vs waiver_amount",
    "payapp.prior_payments vs prior-payment evidence total",
]

NUISANCE_TOLERANCES = {
    # A stratum is balanced when positive and negative class proportions differ
    # by at most this absolute amount after generation selection. If unmet,
    # generation/audit status is BALANCING_FAILED. R28C downgrades the
    # inverse-probability table to a diagnostic because it is circular and uses
    # post-treatment covariates; it cannot rescue a positive skill claim.
    "marginal_abs_difference": 0.03,
    "max_generation_attempts_per_task": 40,
    # Historical frozen fallback text is superseded by R28C: the implemented
    # inverse-propensity table is circular/post-treatment and descriptive only.
    "fallback": "BALANCING_FAILED_plus_descriptive_inverse_probability_diagnostic_only_not_boundedness_validation",
}

PROMPT = """You are reviewing a construction payment application packet.
The packet has five page images: G702 summary, G703 schedule of values,
change-order evidence, prior-payment evidence, and lien-waiver evidence.
Review the documents, cross-check arithmetic and evidence, and report only
exceptions supported by the packet.

Return exactly one JSON object and no other text:
{
  "verdict": "PASS" or "FLAG",
  "exceptions": [
    {
      "type": one of "MATH_ERROR", "OVERPAYMENT", "CO_EXCEEDED",
             "TOTAL_MISMATCH", "RETAINAGE_ERROR", "PRIOR_PAYMENT_ERROR",
             "WAIVER_MISSING", "DOUBLE_COUNT", "PERCENT_INCONSISTENT",
      "severity": "HIGH", "MEDIUM", or "LOW",
      "line": document line or evidence identifier,
      "observed": concise observed figures,
      "corrected": concise corrected figures,
      "citation": page/line citation,
      "correction": concise correction
    }
  ]
}
Use PASS only when exceptions is empty. Do not infer fields that are absent.
"""

TAXONOMY_V06 = {
    "MATH_ERROR": {"severity": "HIGH", "weight": 1.0},
    "OVERPAYMENT": {"severity": "HIGH", "weight": 1.0},
    "CO_EXCEEDED": {"severity": "HIGH", "weight": 1.0},
    "TOTAL_MISMATCH": {"severity": "HIGH", "weight": 1.0},
    "RETAINAGE_ERROR": {"severity": "MEDIUM", "weight": 0.6},
    "PRIOR_PAYMENT_ERROR": {"severity": "MEDIUM", "weight": 0.6},
    "WAIVER_MISSING": {"severity": "MEDIUM", "weight": 0.6},
    "DOUBLE_COUNT": {"severity": "MEDIUM", "weight": 0.6},
    "PERCENT_INCONSISTENT": {"severity": "LOW", "weight": 0.3},
}

POWER_ASSUMPTIONS = {
    "primary_binary_endpoint": "paired verdict correctness, model minus constant_train_best",
    "one_sided_alpha": 0.025,
    "design_cell": {"p10_model_correct_control_wrong": 0.20,
                    "p01_control_correct_model_wrong": 0.10,
                    "n": 400,
                    "exact_conditional_power": 0.951},
    "binding_recalculation": "after generation but before unblinding model outputs; frame cannot be enlarged post hoc",
    "cluster_limitation": "10 generator seeds support only coarse seed-level inference; hierarchical bootstrap and leave-one-seed-out are primary uncertainty statements",
}

PRE_REGISTERED_READINGS = {
    "positive_requires": [
        "independent oracle agreement gate passes",
        "single-field and multi-field nuisance leak audits are BOUNDED",
        "template_ocr_decimal implemented and does not dominate or solve the track",
        "all four Holm-adjusted primary endpoints reject",
        "precision and false-positive gates pass",
        "located recall lower seed-cluster bootstrap bound above zero",
        "stability repeat does not show material raw-output disagreement",
    ],
    "negative_result_is_evidence": True,
    "natural_prevalence_retained": True,
    "flag_all_floor_always_printed": True,
    "stability_min_detection_note": "40 repeats give probability at least about 0.985 of seeing a flip when per-item flip probability is 0.10 under independence",
}

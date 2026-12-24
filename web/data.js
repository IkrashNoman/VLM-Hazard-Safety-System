// Exact snapshot of verified metrics and outputs from ../output/
// Works directly via file:// double-click or any local HTTP server.
window.CEP_DATA = {
  gaWeights: {
    yolo: 0.4186,
    symbolic: 0.3786,
    vlm: 0.2028
  },
  gaParams: {
    w_yolo: 0.7586,
    w_vlm: 0.3676,
    w_symbolic: 0.6862,
    yolo_thresh: 0.24,
    decision_thresh: 0.3708,
    low_light_boost: 0.1713,
    abstain_margin: 0.0653
  },
  detectorComparison: [
    { model: "yolov8n", params_M: 3.14, precision: 0.8489, recall: 0.7931, f1: 0.8200, mAP50: 0.8585, mAP50_95: 0.6542, inference_ms: 3.40 },
    { model: "yolo11n", params_M: 2.61, precision: 0.8635, recall: 0.7981, f1: 0.8295, mAP50: 0.8586, mAP50_95: 0.6559, inference_ms: 3.27 },
    { model: "yolov8s (Winner)", params_M: 11.15, precision: 0.8331, recall: 0.8343, f1: 0.8337, mAP50: 0.8702, mAP50_95: 0.6658, inference_ms: 8.28, winner: true }
  ],
  paradigmComparison: [
    { system: "Symbolic Rules", precision: 0.9802, recall: 0.9900, f1: 0.9851, accuracy: 0.9850, abstain_rate: 0.000, hallucination_rate: 0.00, avg_latency_ms: 0.00 },
    { system: "Pretrained VLM (BLIP)", precision: 0.9167, recall: 0.3300, f1: 0.4853, accuracy: 0.6500, abstain_rate: 0.000, hallucination_rate: 0.48, avg_latency_ms: 774.96 },
    { system: "Neural Detector (YOLO, t=0.35)", precision: 0.9802, recall: 0.9900, f1: 0.9851, accuracy: 0.9850, abstain_rate: 0.000, hallucination_rate: 0.00, avg_latency_ms: 14.34 },
    { system: "GA-Tuned YOLO (t=0.24)", precision: 0.9612, recall: 0.9900, f1: 0.9754, accuracy: 0.9750, abstain_rate: 0.000, hallucination_rate: 0.00, avg_latency_ms: 14.34 },
    { system: "Hybrid Ensemble (all test)", precision: 0.9802, recall: 0.9900, f1: 0.9851, accuracy: 0.9850, abstain_rate: 0.005, hallucination_rate: 0.48, avg_latency_ms: 789.30, winner: true }
  ],
  demoCases: [
    {
      image_id: "IMG_19258",
      condition: "low_light",
      brightness: 20.95,
      yolo_score: 0.0,
      vlm_score: 0.8,
      symbolic_score: 0.0,
      ensemble_score: 0.3336,
      decision: "ABSTAIN_HUMAN_REVIEW",
      recommendation: "Insufficient/conflicting evidence in low-light conditions. Do NOT rely on automation; escalate this image for manual human safety inspection.",
      vlm_caption: "a black and white photo of a stairway",
      detections: ["Pedestrian crosswalk (0.93)"],
      triggered_rules: ["R5_no_hazard_rule_fired"],
      latency_ms: 1693.6,
      img: "../output/09_predictions/IMG_19258_annotated.jpg"
    },
    {
      image_id: "IMG_19229",
      condition: "low_light",
      brightness: 50.73,
      yolo_score: 0.9221,
      vlm_score: 0.45,
      symbolic_score: 0.7,
      ensemble_score: 0.9136,
      decision: "FLAG_HAZARD_HUMAN_CONFIRM",
      recommendation: "Potential public-safety hazard detected (Motorcycle (0.92)). Recommend human verification before any physical intervention or alert.",
      vlm_caption: "a motorcycle parked in a garage with a light on",
      detections: ["Motorcycle (0.92)"],
      triggered_rules: ["R2_prominent_medium_object", "R4_low_light_caution"],
      latency_ms: 948.68,
      img: "../output/09_predictions/IMG_19229_annotated.jpg"
    },
    {
      image_id: "IMG_19209",
      condition: "cluttered_occluded",
      brightness: 128.19,
      yolo_score: 0.0,
      vlm_score: 0.0,
      symbolic_score: 0.2,
      ensemble_score: 0.0757,
      decision: "NO_HAZARD_DETECTED",
      recommendation: "No prominent safety hazard detected under current evidence. Continue standard monitoring.",
      vlm_caption: "a man and woman sitting at a table",
      detections: ["Person (0.94)", "Person (0.91)", "Person (0.46)", "Person (0.35)"],
      triggered_rules: ["R3_cluttered_scene"],
      latency_ms: 840.42,
      img: "../output/09_predictions/IMG_19209_annotated.jpg"
    },
    {
      image_id: "IMG_19211",
      condition: "cluttered_occluded",
      brightness: 122.73,
      yolo_score: 0.0,
      vlm_score: 0.0,
      symbolic_score: 0.2,
      ensemble_score: 0.0757,
      decision: "NO_HAZARD_DETECTED",
      recommendation: "No prominent safety hazard detected under current evidence. Continue standard monitoring.",
      vlm_caption: "a man and woman are sitting at a table",
      detections: ["Person (0.93)", "Person (0.89)", "Person (0.56)", "Person (0.53)"],
      triggered_rules: ["R3_cluttered_scene"],
      latency_ms: 811.04,
      img: "../output/09_predictions/IMG_19211_annotated.jpg"
    },
    {
      image_id: "IMG_19194",
      condition: "clear",
      brightness: 142.88,
      yolo_score: 0.5154,
      vlm_score: 0.45,
      symbolic_score: 1.0,
      ensemble_score: 0.6856,
      decision: "FLAG_HAZARD_HUMAN_CONFIRM",
      recommendation: "Potential public-safety hazard detected (Plant Pot (0.52), Dustbin (0.40)). Recommend human verification before any physical intervention or alert.",
      vlm_caption: "a green plastic pot with a black base",
      detections: ["Plant Pot (0.52)", "Dustbin (0.40)"],
      triggered_rules: ["R1_high_risk_obstacle", "R2_prominent_medium_object"],
      latency_ms: 803.49,
      img: "../output/09_predictions/IMG_19194_annotated.jpg"
    },
    {
      image_id: "IMG_19226",
      condition: "clear",
      brightness: 104.46,
      yolo_score: 0.9366,
      vlm_score: 0.45,
      symbolic_score: 0.55,
      ensemble_score: 0.6915,
      decision: "FLAG_HAZARD_HUMAN_CONFIRM",
      recommendation: "Potential public-safety hazard detected (Motorcycle (0.94)). Recommend human verification before any physical intervention or alert.",
      vlm_caption: "a man in a helmet and leather jacket riding a motorcycle on a dirt road",
      detections: ["Motorcycle (0.94)"],
      triggered_rules: ["R2_prominent_medium_object"],
      latency_ms: 1017.28,
      img: "../output/09_predictions/IMG_19226_annotated.jpg"
    }
  ],
  failureCases: [
    { image_id: "IMG_19384", error_type: "false_negative", condition: "low_light", hazard: "Guard rail", score: 0.0913, caption: "a car driving down a road with a shadow on the road" },
    { image_id: "IMG_19386", error_type: "false_positive", condition: "low_light", hazard: "none", score: 0.7575, caption: "a car driving down a road with a shadow on the ground" },
    { image_id: "IMG_20329", error_type: "false_positive", condition: "low_light", hazard: "none", score: 0.8115, caption: "a bus drives through the rain" }
  ],
  privacy: {
    manifest_total: 400,
    images_with_person: 38,
    pct_person: "9.5%",
    person_boxes: 117,
    method: "Union of GT + YOLOv8s (conf>=0.20) Person boxes, +12% padding, GaussianBlur(radius=24)",
    retention: "Local storage only; no cloud upload or PII database",
    samples: [
      { id: "IMG_20891", count: 19, img: "../output/11_blurred_demo/IMG_20891_anonymized.jpg" },
      { id: "IMG_19209", count: 13, img: "../output/11_blurred_demo/IMG_19209_anonymized.jpg" },
      { id: "IMG_19211", count: 16, img: "../output/11_blurred_demo/IMG_19211_anonymized.jpg" },
      { id: "IMG_20274", count: 56, img: "../output/11_blurred_demo/IMG_20274_anonymized.jpg" },
      { id: "IMG_23110", count: 10, img: "../output/11_blurred_demo/IMG_23110_anonymized.jpg" }
    ]
  },
  hardware: {
    "GPU": "NVIDIA Quadro T1000 (4.0 GB VRAM, CUDA 12.4)",
    "Python / OS": "Python 3.12.10 on Windows 11 (16 CPU threads)",
    "Key Libraries": "torch 2.6.0+cu124, ultralytics 8.4.254, transformers 5.27.1",
    "Winning Weights": "output/04_best_model/best.pt (21.46 MB)",
    "VLM Backbone": "Salesforce/blip-image-captioning-base (FP16 zero-shot)",
    "Dataset": "ROD-Dataset (Kaggle, 24,326 original images)"
  },
  limitations: [
    "Neuro-symbolic coupling: symbolic rules consume fine-tuned YOLOv8s outputs rather than raw pixels.",
    "BLIP proxy hallucination rate (48%) is inflated because ROD-Dataset only annotates 25 classes.",
    "Low-light test subgroup is modest (n=20) and shows the largest F1 drop (0.8235 vs 1.0000 clear; BLIP 0.0000).",
    "Binary hazard evaluation depends on the documented risk-tier ontology; 25-class object detection mAP is reported separately (mAP@50 = 0.8969).",
    "System is strictly decision-support with human-in-the-loop review and never triggers autonomous punitive or safety-critical actions."
  ]
};

"""Explicit source schema and feature contracts. No medical thresholds inferred."""
LIFESTYLE = ("age", "gender", "bmi", "smoking_status", "alcohol_consumption",
             "exercise_level", "diet_type", "sun_exposure", "income_level", "latitude_region")
RDA = tuple(f"{x}_percent_rda" for x in (
    "vitamin_a", "vitamin_c", "vitamin_d", "vitamin_e", "vitamin_b12", "folate", "calcium", "iron"))
LABS = ("hemoglobin_g_dl", "serum_vitamin_d_ng_ml", "serum_vitamin_b12_pg_ml", "serum_folate_ng_ml")
FLAGS = tuple("has_" + s for s in ("night_blindness", "fatigue", "bleeding_gums",
    "bone_pain", "muscle_weakness", "numbness_tingling", "memory_problems", "pale_skin"))
SYMPTOM_NAMES = {s.removeprefix("has_") for s in FLAGS} | {"dry_skin"}
TARGET = "disease_diagnosis"
SECONDARY_TARGET = "has_multiple_deficiencies"
LABELS = ("Anemia", "Healthy", "Night_Blindness", "Rickets_Osteomalacia", "Scurvy")
EXPECTED = LIFESTYLE + RDA + LABS + ("symptoms_count", "symptoms_list") + FLAGS + (TARGET, SECONDARY_TARGET)
CATEGORIES = {
    "gender": ("Female", "Male"),
    "smoking_status": ("Current", "Former", "Never"),
    "alcohol_consumption": ("None", "Moderate", "Heavy"),
    "exercise_level": ("Active", "Light", "Moderate", "Sedentary"),
    "diet_type": ("Omnivore", "Pescatarian", "Vegan", "Vegetarian"),
    "sun_exposure": ("High", "Low", "Moderate"),
    "income_level": ("High", "Low", "Middle"),
    "latitude_region": ("High", "Low", "Mid"),
    TARGET: LABELS,
}
NUMERIC = ("age", "bmi") + RDA + LABS
BINARY = FLAGS + (SECONDARY_TARGET,)
SYMPTOMS = FLAGS + ("has_dry_skin",)
TIERS = {
    "lifestyle": LIFESTYLE,
    "symptoms": LIFESTYLE + SYMPTOMS,
    "labs": LIFESTYLE + SYMPTOMS + LABS,
    "dietary_research": LIFESTYLE + SYMPTOMS + RDA,
}
EXCLUDED = ("symptoms_list", "symptoms_count", TARGET, SECONDARY_TARGET, "row_id")
